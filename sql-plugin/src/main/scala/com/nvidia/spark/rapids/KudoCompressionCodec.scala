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

import ai.rapids.cudf.nvcomp.{BatchedCompressor, BatchedDecompressor,
  BatchedLZ4Compressor, BatchedLZ4Decompressor, BatchedZstdCompressor,
  BatchedZstdDecompressor}

/** Codec-specific behavior for GPU-compressed Kudo shuffle records. */
private[rapids] sealed abstract class KudoCompressionCodec(
    val name: String,
    val frameMagic: Int) {

  def createCompressor(chunkSize: Int, maxBatchMemory: Long): BatchedCompressor

  def createDecompressor(chunkSize: Int): BatchedDecompressor
}

private[rapids] object KudoCompressionCodec {
  val DisabledName: String = "none"

  private case object Zstd extends KudoCompressionCodec("zstd", 0x4B55445A) {
    override def createCompressor(
        chunkSize: Int,
        maxBatchMemory: Long): BatchedCompressor = {
      new BatchedZstdCompressor(chunkSize, maxBatchMemory)
    }

    override def createDecompressor(chunkSize: Int): BatchedDecompressor = {
      new BatchedZstdDecompressor(chunkSize)
    }
  }

  private case object Lz4 extends KudoCompressionCodec("lz4", 0x4B55444C) {
    override def createCompressor(
        chunkSize: Int,
        maxBatchMemory: Long): BatchedCompressor = {
      new BatchedLZ4Compressor(chunkSize, maxBatchMemory)
    }

    override def createDecompressor(chunkSize: Int): BatchedDecompressor = {
      new BatchedLZ4Decompressor(chunkSize)
    }
  }

  private val codecs = Seq(Zstd, Lz4)
  private val codecsByName = codecs.map(codec => codec.name -> codec).toMap
  private val codecsByMagic = codecs.map(codec => codec.frameMagic -> codec).toMap

  val supportedNames: Set[String] = codecsByName.keySet
  val configValues: Set[String] = supportedNames + DisabledName

  def fromName(name: String): KudoCompressionCodec = {
    codecsByName.getOrElse(name,
      throw new IllegalArgumentException(s"unknown kudo compression codec: $name"))
  }

  def fromFrameMagic(magic: Int): Option[KudoCompressionCodec] = codecsByMagic.get(magic)
}
