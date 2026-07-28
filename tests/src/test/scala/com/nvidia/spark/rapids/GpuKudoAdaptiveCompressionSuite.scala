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

package com.nvidia.spark.rapids

import java.io.{ByteArrayInputStream, ByteArrayOutputStream, DataInputStream}

import scala.collection.mutable

import ai.rapids.cudf.Table
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.RapidsConf.ShuffleKudoMode
import com.nvidia.spark.rapids.RapidsPluginImplicits._
import com.nvidia.spark.rapids.jni.kudo.{DumpOption, KudoTableHeader}
import org.scalatest.BeforeAndAfterEach
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.SparkConf
import org.apache.spark.sql.rapids.GpuShuffleEnv
import org.apache.spark.sql.rapids.execution.TrampolineUtil
import org.apache.spark.sql.types.{DataType, IntegerType, StringType}
import org.apache.spark.sql.vectorized.ColumnarBatch

class GpuKudoAdaptiveCompressionSuite extends AnyFunSuite with BeforeAndAfterEach {
  private val dataTypes: Array[DataType] = Array(IntegerType, StringType)

  override def beforeEach(): Unit = {
    super.beforeEach()
    TrampolineUtil.cleanupAnyExistingSession()
  }

  override def afterEach(): Unit = {
    super.afterEach()
    TrampolineUtil.cleanupAnyExistingSession()
  }

  test("adaptive compression policy balances batch benefit and live GPU pressure") {
    val mib = 1024L * 1024
    val totalGpuMemory = 1024L * mib
    val shuffleSize = GpuPartitioning.MIN_SHUFFLE_COMPRESSION_SIZE
    val workingSet = 64L * mib
    val lowPressure = GpuSemaphoreState(
      activeTasks = 1, waitingTasks = 0, maxConcurrentTasks = 4)
    val lightPressure = GpuSemaphoreState(
      activeTasks = 2, waitingTasks = 0, maxConcurrentTasks = 4)
    val moderatePressure = GpuSemaphoreState(
      activeTasks = 2, waitingTasks = 1, maxConcurrentTasks = 4)
    val highPressure = GpuSemaphoreState(
      activeTasks = 4, waitingTasks = 4, maxConcurrentTasks = 4)

    assert(GpuPartitioning.shouldCompress(
      shuffleSize, workingSet, totalGpuMemory, 400L * mib, lowPressure))
    assert(GpuPartitioning.shouldCompress(
      shuffleSize, workingSet, totalGpuMemory, 400L * mib, lightPressure))
    assert(!GpuPartitioning.shouldCompress(
      shuffleSize - 1, workingSet, totalGpuMemory, 400L * mib, lowPressure))
    assert(!GpuPartitioning.shouldCompress(
      shuffleSize, workingSet, totalGpuMemory, 400L * mib, moderatePressure))
    assert(GpuPartitioning.shouldCompress(
      256L * mib, workingSet, totalGpuMemory, 400L * mib, moderatePressure))
    assert(!GpuPartitioning.shouldCompress(
      256L * mib, workingSet, totalGpuMemory, 400L * mib, highPressure))
    assert(!GpuPartitioning.shouldCompress(
      shuffleSize, workingSet, totalGpuMemory, 800L * mib, lowPressure))
    assert(!GpuPartitioning.shouldCompress(
      shuffleSize, 256L * mib, totalGpuMemory, 800L * mib, lowPressure))
  }

  test("adaptive Kudo compression and fallback both round trip") {
    Seq(true, false).foreach { compress =>
      TrampolineUtil.cleanupAnyExistingSession()
      val conf = kudoCompressionConf()
      TestUtils.withGpuSparkSession(conf) { _ =>
        GpuShuffleEnv.init(new RapidsConf(conf))
        val numRows = 50000
        val partitionIndexes = Array(0, numRows / 4, numRows / 2, numRows * 3 / 4)
        val partitioning = new GpuPartitioning {
          override val numPartitions: Int = partitionIndexes.length
          override protected[rapids] def shouldCompress(
              estimatedShuffleSize: Long): Boolean = compress
        }
        val batches = withResource(buildCompressibleBatch(numRows)) { batch =>
          GpuColumnVector.incRefCounts(batch)
          partitioning.sliceInternalGpuOrCpuAndClose(
            batch.numRows(), partitionIndexes, GpuColumnVector.extractColumns(batch))
        }
        try {
          val (serialized, result) = roundTrip(batches.map(_._1).toSeq)
          assert(containsCompressedFrame(serialized) == compress)
          assert(result == expectedCounts(numRows))
        } finally {
          batches.foreach(_._1.close())
        }
      }
    }
  }

  private def kudoCompressionConf(): SparkConf = {
    new SparkConf()
      .set("spark.shuffle.manager", GpuShuffleEnv.RAPIDS_SHUFFLE_CLASS)
      .set(RapidsConf.SHUFFLE_MANAGER_MODE.key, "MULTITHREADED")
      .set(RapidsConf.SHUFFLE_COMPRESSION_ENABLED.key, "true")
      .set(RapidsConf.SHUFFLE_KUDO_SERIALIZER_ENABLED.key, "true")
      .set(RapidsConf.SHUFFLE_KUDO_WRITE_MODE.key, "CPU")
      .set(RapidsConf.SHUFFLE_KUDO_READ_MODE.key, "GPU")
  }

  private def buildCompressibleBatch(numRows: Int): ColumnarBatch = {
    val ints = new Array[java.lang.Integer](numRows)
    val strings = new Array[String](numRows)
    (0 until numRows).foreach { i =>
      ints(i) = if (i % 7 == 0) null else Int.box(i % 100)
      strings(i) = if (i % 11 == 0) null else s"repeated_payload_${i % 13}"
    }
    withResource(new Table.TestBuilder()
        .column(ints: _*)
        .column(strings: _*)
        .build()) { table =>
      GpuColumnVector.from(table, dataTypes)
    }
  }

  private def expectedCounts(numRows: Int): Map[(Option[Int], Option[String]), Int] = {
    (0 until numRows).map { i =>
      val intValue = if (i % 7 == 0) None else Some(i % 100)
      val stringValue = if (i % 11 == 0) None else Some(s"repeated_payload_${i % 13}")
      (intValue, stringValue)
    }.groupBy(identity).map { case (key, values) => (key, values.size) }
  }

  private def createSerializer(): GpuColumnarBatchSerializer = {
    val metrics = Map[String, GpuMetric]().withDefaultValue(NoopMetric)
    new GpuColumnarBatchSerializer(
      metrics, dataTypes, ShuffleKudoMode.GPU, useKudo = true, kudoMeasureBufferCopy = false)
  }

  private def roundTrip(batches: Seq[ColumnarBatch]):
      (Array[Byte], Map[(Option[Int], Option[String]), Int]) = {
    val serializer = createSerializer()
    val byteOutput = new ByteArrayOutputStream()
    withResource(serializer.newInstance().serializeStream(byteOutput)) { output =>
      batches.foreach { batch =>
        output.writeKey(0)
        output.writeValue(batch)
      }
    }
    val bytes = byteOutput.toByteArray
    val deserialized = serializer.newInstance()
      .deserializeStream(new ByteArrayInputStream(bytes))
      .asKeyValueIterator
      .map(_._2)
      .asInstanceOf[Iterator[ColumnarBatch]]
    val readOption = CoalesceReadOption(
      kudoEnabled = true,
      kudoMode = ShuffleKudoMode.GPU,
      kudoDebugMode = DumpOption.Never,
      kudoDebugDumpPrefix = None,
      useAsync = false)
    val metrics = Map[String, GpuMetric]().withDefaultValue(NoopMetric)
    val output = GpuShuffleCoalesceUtils.getGpuShuffleCoalesceIterator(
      deserialized, Long.MaxValue, dataTypes, readOption, metrics).toSeq
    try {
      val rows = mutable.ArrayBuffer[(Option[Int], Option[String])]()
      output.foreach { batch =>
        withResource(GpuColumnVector.extractBases(batch).safeMap(_.copyToHost())) { columns =>
          (0 until batch.numRows()).foreach { row =>
            val intValue = if (columns(0).isNull(row)) None else Some(columns(0).getInt(row))
            val stringValue =
              if (columns(1).isNull(row)) None else Some(columns(1).getJavaString(row))
            rows.append((intValue, stringValue))
          }
        }
      }
      (bytes, rows.groupBy(identity).map { case (key, values) => (key, values.size) })
    } finally {
      output.foreach(_.close())
    }
  }

  private def containsCompressedFrame(bytes: Array[Byte]): Boolean = {
    val input = new DataInputStream(new ByteArrayInputStream(bytes))
    var found = false
    var valid = true
    while (input.available() > 0 && !found && valid) {
      input.mark(Integer.BYTES)
      val magic = input.readInt()
      if (KudoCompressedFrame.codecFor(magic).isDefined) {
        found = true
      } else {
        input.reset()
        val header = KudoTableHeader.readFrom(input).orElse(null)
        if (header == null) {
          valid = false
        } else {
          var remaining = header.getTotalDataLen.toLong
          while (remaining > 0 && valid) {
            val skipped = input.skip(remaining)
            if (skipped <= 0) {
              valid = false
            } else {
              remaining -= skipped
            }
          }
        }
      }
    }
    found
  }
}
