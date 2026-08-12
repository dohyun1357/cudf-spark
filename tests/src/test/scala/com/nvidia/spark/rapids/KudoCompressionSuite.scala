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

import org.scalatest.funsuite.AnyFunSuite

class KudoCompressionSuite extends AnyFunSuite {
  test("codec names and frame magics have one source of truth") {
    val expected = Map("zstd" -> 0x4B55445A, "lz4" -> 0x4B55444C)

    assert(KudoCompressionCodec.supportedNames == expected.keySet)
    assert(KudoCompressionCodec.configValues == expected.keySet + "none")
    expected.foreach { case (name, magic) =>
      assert(KudoCompressionCodec.fromName(name).frameMagic == magic)
      assert(KudoCompressedFrame.magicFor(name) == magic)
      assert(KudoCompressedFrame.codecFor(magic).contains(name))
    }
    assert(KudoCompressedFrame.codecFor(0x4B554430).isEmpty)
    intercept[IllegalArgumentException](KudoCompressionCodec.fromName("unknown"))
    intercept[IllegalArgumentException](KudoCompressedMeta(1, 1L, 1, "unknown"))
  }
}
