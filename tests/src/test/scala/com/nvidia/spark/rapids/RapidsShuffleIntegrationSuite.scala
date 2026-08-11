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

import scala.collection.mutable.ArrayBuffer

import org.scalatest.BeforeAndAfterEach
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.SparkConf
import org.apache.spark.scheduler.{SparkListener, SparkListenerEvent}
import org.apache.spark.sql.SparkSession

/**
 * Listener to capture SparkRapidsShuffleDiskSavingsEvent during tests.
 */
class ShuffleDiskSavingsEventListener extends SparkListener {
  private val events = new ArrayBuffer[SparkRapidsShuffleDiskSavingsEvent]()

  override def onOtherEvent(event: SparkListenerEvent): Unit = {
    event match {
      case e: SparkRapidsShuffleDiskSavingsEvent =>
        synchronized {
          events += e
        }
      case _ =>
    }
  }

  def getEvents: Seq[SparkRapidsShuffleDiskSavingsEvent] = synchronized {
    events.toSeq
  }

  def clear(): Unit = synchronized {
    events.clear()
  }
}

/**
 * Integration test suite for RAPIDS Shuffle Manager.
 * Tests buffer fallback behavior under different configurations:
 * - Verifies SpillablePartialFileHandle memory-to-disk fallback
 * - Tests different partialFileBufferMaxSize settings
 * - Validates forced file-only mode for finalMergeWriter
 *
 * Uses SparkRapidsShuffleDiskSavingsEvent for verification instead of log messages.
 */
class RapidsShuffleIntegrationSuite extends AnyFunSuite with BeforeAndAfterEach {

  private var spark: SparkSession = _
  private var eventListener: ShuffleDiskSavingsEventListener = _

  /**
   * Create SparkSession with custom configuration.
   * Required because partialFileBufferMaxSize is .startupOnly() config.
   *
   * @param maxBufferSize The max buffer size (e.g., "1m", "6m")
   * @param compressionCodec Compression setting:
   *                         - null: use Spark default (compression enabled, default codec)
   *                         - Some(codec): enable compression with specific codec
   *                         - None: explicitly disable compression
   * @param batchSize GPU batch size (default "5m")
   */
  private def createSessionWithConfig(
      maxBufferSize: String,
      compressionCodec: Option[String] = null,
      batchSize: String = "5m",
      kudoCodec: Option[String] = None,
      kudoMapInputBytes: String = "0"): Unit = {
    if (spark != null) {
      spark.stop()
    }
    SparkSession.clearActiveSession()

    val shimVersion = ShimLoader.getShimVersion
    val shuffleManagerClass = s"com.nvidia.spark.rapids.spark" +
      s"${shimVersion.toString.replace(".", "")}." +
      "RapidsShuffleManager"

    val conf = new SparkConf()
      .setMaster("local[4]")
      .setAppName("RapidsShuffleIntegrationTest")
      .set("spark.plugins", "com.nvidia.spark.SQLPlugin")
      .set("spark.rapids.sql.enabled", "true")
      .set("spark.rapids.sql.test.enabled", "true")
      .set("spark.shuffle.manager", shuffleManagerClass)
      .set("spark.shuffle.sort.io.plugin.class",
        "org.apache.spark.shuffle.sort.io.RapidsLocalDiskShuffleDataIO")
      // Enable skipMerge to use MultithreadedShuffleBufferCatalog, which emits
      // SparkRapidsShuffleDiskSavingsEvent that this test suite depends on for verification.
      // skipMerge requires off-heap memory limits to be enabled to prevent OOM.
      .set("spark.rapids.shuffle.multithreaded.skipMerge", "true")
      .set("spark.rapids.memory.host.offHeapLimit.enabled", "true")
      .set("spark.rapids.memory.host.offHeapLimit.size", "10g")

      .set("spark.rapids.memory.host.partialFileBufferInitialSize", "1m")
      .set("spark.rapids.memory.host.partialFileBufferMaxSize", maxBufferSize)
      .set("spark.rapids.sql.batchSizeBytes", batchSize)

    // Set compression configuration
    // null = use Spark default, Some(codec) = specific codec, None = disable compression
    if (compressionCodec != null) {
      compressionCodec match {
        case Some(codec) =>
          conf.set("spark.shuffle.compress", "true")
          conf.set("spark.io.compression.codec", codec)
        case None =>
          conf.set("spark.shuffle.compress", "false")
      }
    }
    // When compressionCodec is null, don't set any compression config (use Spark defaults)

    // Device-side kudo payload compression. Enabling the codec is the whole opt-in: it also
    // forces GPU kudo slicing and makes the shuffle manager skip Spark's host codec on BOTH
    // the write and read sides. Exercising it here, through the real threaded writer and
    // reader, is what proves those two sides agree.
    kudoCodec.foreach { c =>
      conf.set("spark.rapids.shuffle.kudo.serializer.compression.codec", c)
      // The map-input prior decides per exchange whether to compress, and local test data is
      // far below any sane threshold. Pin the absolute override to 0 (compress everything) so
      // these tests exercise the compression path rather than silently declining it.
      conf.set("spark.rapids.shuffle.kudo.serializer.compression.mapInputBytes",
        kudoMapInputBytes)
    }

    spark = SparkSession.builder().config(conf).getOrCreate()

    // Add event listener to capture shuffle events
    eventListener = new ShuffleDiskSavingsEventListener()
    spark.sparkContext.addSparkListener(eventListener)
  }

  /** Backwards-compatible helper - uses default compression */
  private def createSessionWithBufferConfig(maxBufferSize: String): Unit = {
    createSessionWithConfig(maxBufferSize)
  }

  override def beforeEach(): Unit = {
    super.beforeEach()

    // Clean up any existing session before each test
    SparkSession.getActiveSession.foreach(_.stop())
    SparkSession.clearActiveSession()
    SparkSession.clearDefaultSession()
  }

  override def afterEach(): Unit = {
    try {
      if (spark != null) {
        spark.stop()
        spark = null
      }
      eventListener = null
    } finally {
      SparkSession.clearActiveSession()
      SparkSession.clearDefaultSession()
      super.afterEach()
    }
  }

  /**
   * Aggregate statistics from all captured events.
   */
  private def aggregateStats(): (Long, Long, Int, Int, Int) = {
    val events = eventListener.getEvents
    val bytesFromMemory = events.map(_.bytesFromMemory).sum
    val bytesFromDisk = events.map(_.bytesFromDisk).sum
    val numExpansions = events.map(_.numExpansions).sum
    val numSpills = events.map(_.numSpills).sum
    val numForcedFileOnly = events.map(_.numForcedFileOnly).sum
    (bytesFromMemory, bytesFromDisk, numExpansions, numSpills, numForcedFileOnly)
  }

  test("shuffle with join - 1MB max buffer triggers spill") {
    // Test verifying buffer fallback with small max buffer size
    // Setup: 1MB max buffer, 1MB initial buffer, 5MB GPU batch size
    // Expected: Serialized data (~4MB) exceeds 1MB limit, triggers spill to disk
    createSessionWithBufferConfig("1m")

    val df1 = spark.range(0, 3000000, 1, 3)
      .selectExpr(
        "id as key",
        "id * 2 as value1",
        "concat('left_', cast(id as string)) as left_str"
      )

    val df2 = spark.range(0, 30000000, 1, 3)
      .selectExpr(
        "id as key",
        "id * 3 as value2",
        "concat('right_', cast(id as string)) as right_str"
      )

    val result = df1.join(df2, "key")
      .selectExpr("key", "value1", "value2")
      .collect()

    assert(result.length == 3000000, "Should have 3M joined rows")

    // Wait for events to be posted (async)
    Thread.sleep(2000)

    val (bytesFromMemory, bytesFromDisk, numExpansions, numSpills, numForcedFileOnly) =
      aggregateStats()

    // Verify: buffer cannot expand beyond 1MB, must spill to disk or use file-only
    assert(bytesFromDisk > 0 || numSpills > 0 || numForcedFileOnly > 0,
      s"Expected data from disk or spills/file-only with 1MB max buffer. " +
        s"bytesFromMemory=$bytesFromMemory, bytesFromDisk=$bytesFromDisk, " +
        s"numExpansions=$numExpansions, numSpills=$numSpills, numForcedFileOnly=$numForcedFileOnly")
  }

  test("shuffle with join - 6MB max buffer avoids spill") {
    // Test verifying buffer stays in memory with sufficient max buffer size
    // Setup: 6MB max buffer, 1MB initial buffer, 5MB GPU batch size
    // Expected: Serialized data (~4MB) fits within 6MB limit via buffer expansion
    createSessionWithBufferConfig("6m")

    val df1 = spark.range(0, 3000000, 1, 3)
      .selectExpr(
        "id as key",
        "id * 2 as value1",
        "concat('left_', cast(id as string)) as left_str"
      )

    val df2 = spark.range(0, 30000000, 1, 3)
      .selectExpr(
        "id as key",
        "id * 3 as value2",
        "concat('right_', cast(id as string)) as right_str"
      )

    val result = df1.join(df2, "key")
      .selectExpr("key", "value1", "value2")
      .collect()

    assert(result.length == 3000000, "Should have 3M joined rows")

    // Wait for events to be posted (async)
    Thread.sleep(2000)

    val (bytesFromMemory, bytesFromDisk, numExpansions, numSpills, numForcedFileOnly) =
      aggregateStats()

    // Verify: buffer expands to accommodate data, no spill to disk
    // Note: numForcedFileOnly may be > 0 for final merge operations
    assert(bytesFromMemory > 0 && numExpansions > 0 && numSpills == 0,
      s"Expected data from memory with expansions, no spills with 6MB max buffer. " +
        s"bytesFromMemory=$bytesFromMemory, bytesFromDisk=$bytesFromDisk, " +
        s"numExpansions=$numExpansions, numSpills=$numSpills, numForcedFileOnly=$numForcedFileOnly")
  }

  // ============================================================================
  // Multi-segment compression tests
  // Tests that multiple shuffle segments work correctly with different codecs
  // ============================================================================

  /**
   * Run a shuffle query that generates multiple segments (batches) and verify correctness.
   * Uses small batch size to force multiple batches per task.
   *
   * @param codec Compression codec name (lz4, snappy, zstd) or None for no compression
   */
  private def runMultiSegmentShuffleTest(codec: Option[String],
      kudoCodec: Option[String] = None): Unit = {
    // Use small batch size (1MB) to force multiple segments per shuffle task
    // With 6MB max buffer, data will stay in memory
    createSessionWithConfig(
      maxBufferSize = "6m",
      compressionCodec = codec,
      batchSize = "1m",  // Small batch = more segments
      kudoCodec = kudoCodec
    )

    // Assert the compression configuration is as expected
    val conf = spark.sparkContext.getConf
    codec.foreach { expectedCodec =>
      assert(conf.get("spark.shuffle.compress", "true") == "true",
        "Shuffle compression should be enabled")
      val actualCodec = conf.get("spark.io.compression.codec", "lz4")
      assert(actualCodec == expectedCodec,
        s"Expected compression codec $expectedCodec but got $actualCodec")
    }
    if (codec.isEmpty) {
      val compressEnabled = conf.get("spark.shuffle.compress", "true")
      assert(compressEnabled == "false",
        s"Shuffle compression should be disabled, but got $compressEnabled")
    }

    // Create data that will produce multiple batches when shuffled
    val df1 = spark.range(0, 1000000, 1, 4)
      .selectExpr(
        "id as key",
        "id * 2 as value1",
        "concat('str_', cast(id % 1000 as string)) as str_col"
      )

    val df2 = spark.range(0, 1000000, 1, 4)
      .selectExpr(
        "id as key",
        "id * 3 as value2"
      )

    // Join triggers shuffle with multiple segments due to small batch size
    val result = df1.join(df2, "key")
      .groupBy("str_col")
      .count()
      .collect()

    // Verify we got results (correctness check)
    val codecDesc = codec.getOrElse("no compression")
    assert(result.length == 1000, s"Expected 1000 distinct str_col values with $codecDesc")
    assert(result.map(_.getLong(1)).sum == 1000000,
      s"Total count should be 1M with $codecDesc")

    // Wait for events
    Thread.sleep(2000)

    val events = eventListener.getEvents
    assert(events.nonEmpty, s"Should have shuffle events with $codecDesc")
  }

  test("multi-segment shuffle without compression") {
    runMultiSegmentShuffleTest(None)
  }

  test("multi-segment shuffle with lz4 compression") {
    runMultiSegmentShuffleTest(Some("lz4"))
  }

  test("multi-segment shuffle with snappy compression") {
    runMultiSegmentShuffleTest(Some("snappy"))
  }

  test("multi-segment shuffle with zstd compression") {
    runMultiSegmentShuffleTest(Some("zstd"))
  }

  // ============================================================================
  // Device-side (nvcomp) kudo payload compression
  //
  // These run the same join/groupBy through the real RapidsShuffleManager, so they cover
  // what the serializer round-trip tests cannot: the threaded writer and reader agreeing
  // about whether Spark's host codec was applied. Host compression is left ON (lz4) so the
  // bypass is actually doing something -- if the write side skipped it and the read side did
  // not, the reader would feed raw KUD0/KUDZ bytes to an lz4 stream and fail here.
  // ============================================================================

  test("multi-segment shuffle with GPU kudo zstd payload compression") {
    runMultiSegmentShuffleTest(Some("lz4"), kudoCodec = Some("zstd"))
  }

  test("multi-segment shuffle with GPU kudo lz4 payload compression") {
    // lz4 measures near 1.0x on the padded kudo layout, so most partitions take the
    // incompressible raw-record fallback: this is the mixed KUD0/KUDL stream.
    runMultiSegmentShuffleTest(Some("lz4"), kudoCodec = Some("lz4"))
  }

  test("GPU kudo compression with host shuffle compression disabled") {
    // The bypass builds its SerializerManager from a conf clone. Make sure it still behaves
    // when the user has already turned host compression off globally.
    runMultiSegmentShuffleTest(None, kudoCodec = Some("zstd"))
  }

  /**
   * Shuffles a low-cardinality, repetitive dataset and returns total shuffle bytes written.
   * The payload has to be compressible for this to measure anything: on high-entropy data
   * every partition takes the incompressible raw-record fallback, and because enabling the
   * codec also skips Spark's host codec, the result is then LARGER than the host-compressed
   * baseline rather than smaller.
   */
  private def measureShuffleBytes(kudoCodec: Option[String],
      kudoMapInputBytes: String = "0"): (Long, Boolean) = {
    createSessionWithConfig(maxBufferSize = "6m", compressionCodec = Some("lz4"),
      batchSize = "1m", kudoCodec = kudoCodec, kudoMapInputBytes = kudoMapInputBytes)
    val bytes = new java.util.concurrent.atomic.AtomicLong(0L)
    spark.sparkContext.addSparkListener(new SparkListener {
      override def onTaskEnd(e: org.apache.spark.scheduler.SparkListenerTaskEnd): Unit = {
        Option(e.taskMetrics).foreach { m =>
          bytes.addAndGet(m.shuffleWriteMetrics.bytesWritten)
        }
      }
    })
    val engaged =
      new RapidsConf(spark.sparkContext.getConf).shuffleKudoCompressionRequested
    val df = spark.range(0, 4000000, 1, 8).selectExpr(
      "cast(id % 1000 as int) as key",
      "concat('repeated_payload_', cast(id % 13 as string)) as str_col",
      "cast(id % 7 as int) as v")
    val result = df.groupBy("key", "str_col").agg(org.apache.spark.sql.functions.sum("v"))
      .collect()
    assert(result.nonEmpty)
    Thread.sleep(2000)
    (bytes.get(), engaged)
  }

  test("an exchange the map-input prior declines keeps Spark's host compression") {
    // The compression decision is per exchange, but the shuffle manager's host-codec bypass
    // used to be derived from configuration alone. A declined exchange therefore wrote raw
    // payloads while the writer still skipped host lz4, sending UNCOMPRESSED bytes to disk
    // where the baseline had lz4-compressed ones. On Spark-GH that tripled two NDS-H stages
    // (155->450 GB and 146->417 GB) and masked ~1TB of real savings elsewhere.
    val (plain, _) = measureShuffleBytes(None)
    // Codec configured, but a threshold no test plan can reach, so every exchange declines.
    val (declined, _) = measureShuffleBytes(Some("zstd"), kudoMapInputBytes = "1t")
    assert(plain > 0 && declined > 0,
      s"expected non-zero shuffle bytes, got plain=$plain declined=$declined")
    val ratio = declined.toDouble / plain.toDouble
    assert(ratio < 1.10,
      s"a declined exchange lost host compression: plain=$plain declined=$declined " +
        f"ratio=$ratio%.4f -- the host-codec bypass is not following the per-exchange decision")
  }

  test("GPU kudo compression actually shrinks the bytes written") {
    // The correctness tests above would pass just as happily if compression never engaged,
    // so pin the thing that makes this feature worth having. Both arms leave Spark's host
    // lz4 enabled; the kudo arm replaces it with device zstd over the whole serialized
    // payload, which measured 0.66-0.71x on NDS/NDS-H.
    val (plain, plainEngaged) = measureShuffleBytes(None)
    val (compressed, compressedEngaged) = measureShuffleBytes(Some("zstd"))
    assert(!plainEngaged, "device compression must be off in the baseline arm")
    assert(compressedEngaged, "device compression did not engage: the config gate declined")
    assert(plain > 0 && compressed > 0,
      s"expected non-zero shuffle bytes, got plain=$plain compressed=$compressed")
    val ratio = compressed.toDouble / plain.toDouble
    assert(ratio < 0.95,
      s"device compression did not shrink shuffle bytes: plain=$plain compressed=$compressed " +
        f"ratio=$ratio%.4f")
  }

}
