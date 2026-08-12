/*
 * Copyright (c) 2026, NVIDIA CORPORATION.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package org.apache.spark.sql.rapids.execution

import com.nvidia.spark.rapids.RapidsConf

import org.apache.spark.sql.execution.{ExecSubqueryExpression, SparkPlan}
import org.apache.spark.sql.execution.adaptive.QueryStageExec
import org.apache.spark.sql.rapids.GpuFileSourceScanExec

private[rapids] case class KudoCompressionDecision(
    enabled: Boolean,
    estimatedInputBytes: Long,
    thresholdBytes: Long)

/** Computes the plan-time, per-exchange Kudo compression decision. */
private[rapids] object KudoCompressionDecision {
  private val SaneRuntimeStatisticsLimit = BigInt(1L << 50)

  def apply(
      child: SparkPlan,
      conf: RapidsConf,
      defaultParallelism: Int): KudoCompressionDecision = {
    val threshold = effectiveThreshold(
      conf.shuffleKudoCompressionMapInputBytes,
      conf.shuffleKudoCompressionMapInputBytesPerSlot,
      defaultParallelism)
    val estimatedInput = estimateInputBytes(child)
    KudoCompressionDecision(estimatedInput >= threshold, estimatedInput, threshold)
  }

  private[rapids] def effectiveThreshold(
      absoluteBytes: Long,
      bytesPerSlot: Long,
      defaultParallelism: Int): Long = {
    if (absoluteBytes >= 0) {
      absoluteBytes
    } else {
      val slots = math.max(defaultParallelism, 1)
      val scaled = BigInt(bytesPerSlot) * slots
      scaled.max(BigInt(Long.MinValue)).min(BigInt(Long.MaxValue)).toLong
    }
  }

  private def estimateInputBytes(child: SparkPlan): Long = {
    try {
      child.collectLeaves().map {
        case scan: GpuFileSourceScanExec
            if !scan.partitionFilters.exists(ExecSubqueryExpression.hasSubquery) =>
          val fileBytes = scan.selectedPartitions.map(_.files.map(_.getLen).sum).sum
          val fullSize = math.max(scan.relation.dataSchema.defaultSize, 1)
          val projectedFraction =
            math.min(scan.requiredSchema.defaultSize.toDouble / fullSize, 1.0)
          (fileBytes.toDouble * projectedFraction).toLong
        case queryStage: QueryStageExec =>
          val size = queryStage.getRuntimeStatistics.sizeInBytes
          if (size < SaneRuntimeStatisticsLimit) size.toLong else 0L
        case _ => 0L
      }.sum
    } catch {
      case scala.util.control.NonFatal(_) => 0L
    }
  }
}
