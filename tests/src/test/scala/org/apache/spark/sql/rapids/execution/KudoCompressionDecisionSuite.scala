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

import org.scalatest.funsuite.AnyFunSuite

class KudoCompressionDecisionSuite extends AnyFunSuite {
  test("compression threshold honors the absolute override and scales per slot") {
    val bytesPerSlot = 512L * 1024 * 1024

    assert(KudoCompressionDecision.effectiveThreshold(
      absoluteBytes = 42L, bytesPerSlot = bytesPerSlot, defaultParallelism = 160) == 42L)
    assert(KudoCompressionDecision.effectiveThreshold(
      absoluteBytes = -1L,
      bytesPerSlot = bytesPerSlot,
      defaultParallelism = 160) == 80L * 1024 * 1024 * 1024)
    assert(KudoCompressionDecision.effectiveThreshold(
      absoluteBytes = -1L, bytesPerSlot = bytesPerSlot, defaultParallelism = 0) == bytesPerSlot)
  }

  test("derived compression threshold saturates instead of overflowing") {
    assert(KudoCompressionDecision.effectiveThreshold(
      absoluteBytes = -1L,
      bytesPerSlot = Long.MaxValue,
      defaultParallelism = 2) == Long.MaxValue)
    assert(KudoCompressionDecision.effectiveThreshold(
      absoluteBytes = -1L,
      bytesPerSlot = Long.MinValue,
      defaultParallelism = 2) == Long.MinValue)
  }
}
