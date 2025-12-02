# Copyright 2018 The JAX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from __future__ import annotations

from functools import partial
import itertools
import math
import operator
import platform
import types
import unittest
from unittest import SkipTest

from absl.testing import absltest
from absl.testing import parameterized

import numpy as np

import jax
from jax._src import core
from jax import lax
import jax.numpy as jnp
from jax.test_util import check_grads
import jax.util

from jax.interpreters import batching
from jax.interpreters import xla
from jax._src import array
from jax._src import config
from jax._src import dtypes
from jax._src import lax_reference
from jax._src import test_util as jtu
from jax._src.interpreters import mlir
from jax._src.interpreters import pxla
from jax._src.internal_test_util import lax_test_util
from jax._src.lax import lax as lax_internal
from jax._src.util import NumpyComplexWarning, safe_zip
from jax._src.tree_util import tree_map

config.parse_flags_with_absl()

# Check if batching dimensions are supported in GatherDimensionNumbers
_GATHER_BATCHING_SUPPORTED = False
try:
  _test_gather_dnums = lax.GatherDimensionNumbers(
      offset_dims=(), collapsed_slice_dims=(1,),
      start_index_map=(1,), operand_batching_dims=(0,),
      start_indices_batching_dims=(0,))
  _GATHER_BATCHING_SUPPORTED = True
except TypeError:
  pass

# Check if batching dimensions are supported in ScatterDimensionNumbers
_SCATTER_BATCHING_SUPPORTED = False
try:
  _test_scatter_dnums = lax.ScatterDimensionNumbers(
      update_window_dims=(), inserted_window_dims=(1,),
      scatter_dims_to_operand_dims=(1,), operand_batching_dims=(0,),
      scatter_indices_batching_dims=(0,))
  _SCATTER_BATCHING_SUPPORTED = True
except TypeError:
  pass

# Define test cases for gather operations with batching dimensions
if _GATHER_BATCHING_SUPPORTED:
  _GATHER_TEST_CASES = [
      ((2, 5), np.array([[[0], [2]], [[1], [1]]]),
       lax.GatherDimensionNumbers(
           offset_dims=(), collapsed_slice_dims=(1,),
           start_index_map=(1,), operand_batching_dims=(0,),
           start_indices_batching_dims=(0,)),
       (1, 1)),
      ((2, 3, 10), np.array([[[0], [1]], [[2], [3]], [[4], [5]]]),
       lax.GatherDimensionNumbers(
           offset_dims=(2,), collapsed_slice_dims=(),
           start_index_map=(2,), operand_batching_dims=(0, 1),
           start_indices_batching_dims=(1, 0)),
       (1, 1, 3))
  ]
else:
  # Dummy test case to avoid empty parameter list
  _GATHER_TEST_CASES = [
      ((2, 5), np.array([[[0], [2]]]),
       lax.GatherDimensionNumbers(
           offset_dims=(), collapsed_slice_dims=(1,),
           start_index_map=(1,)),
       (1, 1))
  ]

# Define test cases for gather shape checking
if _GATHER_BATCHING_SUPPORTED:
  _GATHER_SHAPE_TEST_CASES = [
    ("MismatchingElidedWindowDimsV2", (10, 9, 8, 7, 6, 5), (10, 4, 3, 2, 4),
     lax.GatherDimensionNumbers(
         offset_dims=(4, 5, 6, 7, 8), collapsed_slice_dims=(4,),
         start_index_map=(1, 2, 3, 4), operand_batching_dims=(0,),
         start_indices_batching_dims=(0,)),
     (10, 9, 8, 7, 6, 5),
     ("All components of the offset index in a gather op must either be a "
      "offset dimension or explicitly collapsed/batching")),
    ("RepeatedOperandBatchingDims", (10, 9, 8, 7, 6), (5, 4, 3, 2, 3),
     lax.GatherDimensionNumbers(
         offset_dims=(4, 5, 6), collapsed_slice_dims=(0, 1),
         start_index_map=(0, 1, 4), operand_batching_dims=(2, 3, 3)),
     (10, 9, 8, 7, 6),
     "operand_batching_dims in gather op must not repeat"),
    ("NonAscendingOperandBatchingDims", (10, 9, 8, 7, 6), (5, 4, 3, 2, 3),
     lax.GatherDimensionNumbers(
         offset_dims=(4, 5, 6), collapsed_slice_dims=(0, 1),
         start_index_map=(0, 1, 4), operand_batching_dims=(3, 2)),
     (10, 9, 8, 7, 6),
     "operand_batching_dims in gather op must be sorted"),
    ("OutOfBoundsOperandBatchingDims", (10, 9, 8, 7, 6),
     (5, 4, 3, 2, 5),
     lax.GatherDimensionNumbers(
         offset_dims=(4, 5, 6), collapsed_slice_dims=(0, 1),
         start_index_map=(0, 1, 2, 3, 4),
         operand_batching_dims=(0, 10)),
     (10, 9, 8, 7, 6),
     "Invalid operand_batching_dims set in gather op; valid range is"),
    ("NonDisjointCollapsedAndBatchingDims", (10, 9, 8, 7, 6),
     (5, 4, 3, 2, 3),
     lax.GatherDimensionNumbers(
         offset_dims=(4, 5, 6), collapsed_slice_dims=(0, 1, 2),
         start_index_map=(0, 1, 4), operand_batching_dims=(2, 3)),
     (10, 9, 8, 7, 6),
     ("collapsed_slice_dims and operand_batching_dims in gather op must be "
      "disjoint")),
    ("NonDisjointStartIndexMapAndBatchingDims", (10, 9, 8, 7, 6),
     (5, 4, 3, 2, 4),
     lax.GatherDimensionNumbers(
         offset_dims=(4, 5, 6), collapsed_slice_dims=(0, 1),
         start_index_map=(0, 1, 2, 4), operand_batching_dims=(2, 3)),
     (10, 9, 8, 7, 6),
     ("start_index_map and operand_batching_dims in gather op must be "
      "disjoint")),
    ("WindowBoundsNot1ForBatchingDim", (10, 9, 8, 7, 6), (9, 4, 3, 2, 4),
     lax.GatherDimensionNumbers(
         offset_dims=(4, 5, 6, 7), collapsed_slice_dims=(),
         start_index_map=(0, 2, 3, 4), operand_batching_dims=(1,),
         start_indices_batching_dims=(0,)),
     (10, 9, 8, 7, 6),
     ("Gather op can only have operand batching dims with bound 0/1, but "
      "bound is 9 for index 1 at position 0.")),
    ("RepeatedStartIndicesBatchingDims", (10, 9, 8, 7, 6), (5, 4, 3, 2, 5),
     lax.GatherDimensionNumbers(
         offset_dims=(4, 5, 6), collapsed_slice_dims=(0, 1),
         start_index_map=(0, 1, 2, 3, 4),
         start_indices_batching_dims=(0, 1, 0)),
     (10, 9, 8, 7, 6),
     "start_indices_batching_dims in gather op must not repeat"),
    ("OutOfBoundsStartIndicesBatchingDims", (10, 9, 8, 7, 6),
     (5, 4, 3, 2, 5),
     lax.GatherDimensionNumbers(
         offset_dims=(4, 5, 6), collapsed_slice_dims=(0, 1),
         start_index_map=(0, 1, 2, 3, 4),
         start_indices_batching_dims=(0, 5)),
     (10, 9, 8, 7, 6),
     "Invalid start_indices_batching_dims set in gather op; valid range"),
    ("IndexVectorDimInStartIndicesBatchingDims", (10, 9, 8, 7, 6),
     (5, 4, 3, 2, 5),
     lax.GatherDimensionNumbers(
         offset_dims=(4, 5, 6), collapsed_slice_dims=(0, 1),
         start_index_map=(0, 1, 2, 3, 4),
         start_indices_batching_dims=(0, 4)),
     (10, 9, 8, 7, 6),
     ("Gather op cannot have the index vector dimension as a batching "
      "dimension")),
    ("MismatchingNumberOfBatchingDims", (10, 9, 8, 7, 6), (5, 4, 3, 2, 4),
     lax.GatherDimensionNumbers(
         offset_dims=(4, 5, 6), collapsed_slice_dims=(1, 2),
         start_index_map=(1, 2, 3, 4), operand_batching_dims=(0,),
         start_indices_batching_dims=(0, 1)),
     (10, 9, 8, 7, 6),
     ("Gather op requires equal numbers of operand_batching_dims and "
      "start_indices_batching_dims")),
    ("MismatchingBatchingDimSizes", (10, 9, 8, 7, 6), (10, 9, 3, 2, 3),
     lax.GatherDimensionNumbers(
         offset_dims=(4, 5, 6, 7, 8), collapsed_slice_dims=(2, 3, 4),
         start_index_map=(2, 3, 4), operand_batching_dims=(0, 1),
         start_indices_batching_dims=(1, 0)),
     (10, 9, 8, 7, 6),
     ("Gather op requires operand batching dimensions and indices batching "
      "dimensions to have the same shape"))
  ]
else:
  # Dummy test case to avoid empty parameter list
  _GATHER_SHAPE_TEST_CASES = [
    ("Dummy", (2, 5), (2, 1),
     lax.GatherDimensionNumbers(
         offset_dims=(), collapsed_slice_dims=(1,),
         start_index_map=(1,)),
     (1, 1),
     "dummy test case")
  ]

# Define test cases for scatter operations with batching dimensions
if _SCATTER_BATCHING_SUPPORTED:
  _SCATTER_TEST_CASES = [
      ((2, 5), np.array([[[0], [2]], [[1], [1]]]), (2, 2),
       lax.ScatterDimensionNumbers(
           update_window_dims=(), inserted_window_dims=(1,),
           scatter_dims_to_operand_dims=(1,), operand_batching_dims=(0,),
           scatter_indices_batching_dims=(0,))),
      ((2, 3, 10), np.array([[[0], [1]], [[2], [3]], [[4], [5]]]),
       (3, 2, 3), lax.ScatterDimensionNumbers(
           update_window_dims=(2,), inserted_window_dims=(),
           scatter_dims_to_operand_dims=(2,), operand_batching_dims=(0, 1),
           scatter_indices_batching_dims=(1, 0)))
  ]
else:
  # Dummy test case to avoid empty parameter list
  _SCATTER_TEST_CASES = [
      ((2, 5), np.array([[[0], [2]]]), (2, 2),
       lax.ScatterDimensionNumbers(
           update_window_dims=(), inserted_window_dims=(1,),
           scatter_dims_to_operand_dims=(1,)))
  ]

# Define test cases for scatter shape checking
_SCATTER_SHAPE_TEST_CASES = []
if _SCATTER_BATCHING_SUPPORTED:
  _SCATTER_SHAPE_TEST_CASES = [
      ("InsufficientWindowDimsV2", (10, 49, 48, 47, 46, 45),
       (10, 9, 8, 7, 3), (10, 9, 8, 7, 3, 2, 4),
       lax.ScatterDimensionNumbers(
           update_window_dims=(4, 5, 6), inserted_window_dims=(1,),
           scatter_dims_to_operand_dims=(1, 2, 3),
           operand_batching_dims=(0,),
           scatter_indices_batching_dims=(0,)),
       ("Scatter op has window of size 5; doesn't match operand of "
        "rank 6.")),
      ("RepeatedOperandBatchingDims", (50, 49, 48, 47, 46),
       (10, 9, 8, 7, 5), (10, 9, 8, 7, 3, 2, 4),
       lax.ScatterDimensionNumbers(
           update_window_dims=(4, 5, 6), inserted_window_dims=(0, 1),
           scatter_dims_to_operand_dims=(0, 1, 2, 3, 4),
           operand_batching_dims=(2, 3, 3)),
       "operand_batching_dims in scatter op must not repeat"),
      ("NonAscendingOperandBatchingDims", (50, 49, 48, 47, 46),
       (10, 9, 8, 7, 5), (10, 9, 8, 7, 3, 2, 4),
       lax.ScatterDimensionNumbers(
           update_window_dims=(4, 5, 6), inserted_window_dims=(0, 1),
           scatter_dims_to_operand_dims=(0, 1, 2, 3, 4),
           operand_batching_dims=(3, 2)),
       "operand_batching_dims in scatter op must be sorted"),
      ("OutOfBoundsOperandBatchingDims", (50, 49, 48, 47, 46),
       (10, 9, 8, 7, 5), (10, 9, 8, 7, 3, 2, 4),
       lax.ScatterDimensionNumbers(
           update_window_dims=(4, 5, 6), inserted_window_dims=(0, 1),
           scatter_dims_to_operand_dims=(0, 1, 2, 3, 4),
           operand_batching_dims=(0, 10)),
       "Invalid operand_batching_dims set in scatter op"),
      ("NonDisjointInsertedAndBatchingDims", (50, 49, 48, 47, 46),
       (10, 9, 8, 7, 5), (10, 9, 8, 7, 3, 2, 4),
       lax.ScatterDimensionNumbers(
           update_window_dims=(4, 5, 6), inserted_window_dims=(0, 1, 2),
           scatter_dims_to_operand_dims=(0, 1, 2, 3, 4),
           operand_batching_dims=(2, 3)),
       ("inserted_window_dims and operand_batching_dims in scatter op "
        "must be disjoint")),
      ("NonDisjointScatterDimsToOperandDimsAndBatchingDims",
       (50, 49, 48, 47, 46), (10, 9, 8, 7, 5), (10, 9, 8, 7, 3, 2, 4),
       lax.ScatterDimensionNumbers(
           update_window_dims=(4, 5, 6), inserted_window_dims=(0, 1),
           scatter_dims_to_operand_dims=(0, 1, 2, 3, 4),
           operand_batching_dims=(2, 4)),
       ("scatter_dims_to_operand_dims and operand_batching_dims in "
        "scatter op must be disjoint")),
      ("RepeatedScatterIndicesBatchingDims", (50, 49, 48, 47, 46),
       (10, 9, 8, 7, 5), (10, 9, 8, 7, 3, 2, 4),
       lax.ScatterDimensionNumbers(
           update_window_dims=(4, 5, 6), inserted_window_dims=(0, 1),
           scatter_dims_to_operand_dims=(0, 1, 2, 3, 4),
           scatter_indices_batching_dims=(0, 1, 0)),
       "scatter_indices_batching_dims in scatter op must not repeat"),
      ("OutOfBoundsScatterIndicesBatchingDims", (50, 49, 48, 47, 46),
       (10, 9, 8, 7, 5), (10, 9, 8, 7, 3, 2, 4),
       lax.ScatterDimensionNumbers(
           update_window_dims=(4, 5, 6), inserted_window_dims=(0, 1),
           scatter_dims_to_operand_dims=(0, 1, 2, 3, 4),
           scatter_indices_batching_dims=(0, 5)),
       "Invalid scatter_indices_batching_dims set in scatter op"),
      ("IndexVectorDimInScatterIndicesBatchingDims", (50, 49, 48, 47, 46),
       (10, 9, 8, 7, 5), (10, 9, 8, 7, 3, 2, 4),
       lax.ScatterDimensionNumbers(
           update_window_dims=(4, 5, 6), inserted_window_dims=(0, 1),
           scatter_dims_to_operand_dims=(0, 1, 2, 3, 4),
           scatter_indices_batching_dims=(0, 4)),
       ("Scatter op cannot have the index vector dimension as a "
        "batching dimension")),
      ("MismatchingNumberOfBatchingDims", (50, 49, 48, 47, 46),
       (10, 9, 8, 7, 5), (10, 9, 8, 7, 3, 2, 4),
       lax.ScatterDimensionNumbers(
           update_window_dims=(4, 5, 6), inserted_window_dims=(0, 1),
           scatter_dims_to_operand_dims=(0, 1, 2, 3, 4),
           operand_batching_dims=(2,),
           scatter_indices_batching_dims=(0, 1)),
       "scatter_dims_to_operand_dims and operand_batching_dims in scatter op must be disjoint"),
      ("MismatchingBatchingDimSizes", (10, 9, 48, 47, 46),
       (10, 9, 8, 7, 5), (10, 9, 8, 7, 3, 2, 4),
       lax.ScatterDimensionNumbers(
           update_window_dims=(4, 5, 6), inserted_window_dims=(2, 3, 4),
           scatter_dims_to_operand_dims=(2, 3, 4),
           operand_batching_dims=(0, 1),
           scatter_indices_batching_dims=(1, 0)),
       ("Scatter op requires operand batching dimensions and indices "
        "batching dimensions to have the same shape")),
      ("MismatchingUpdateBatchingDimSizes", (10, 9, 48, 47, 46),
       (10, 9, 8, 7, 5), (9, 10, 8, 7, 48, 47, 46),
       lax.ScatterDimensionNumbers(
           update_window_dims=(4, 5, 6), inserted_window_dims=(),
           scatter_dims_to_operand_dims=(2, 3, 4),
           operand_batching_dims=(0, 1),
           scatter_indices_batching_dims=(1, 0)),
       "Scatter op requires operand batching dimensions and indices batching dimensions to have the same shape")
  ]
else:
  # Dummy test case to avoid empty parameter list
  _SCATTER_SHAPE_TEST_CASES = [
    ("Dummy", (2, 5), (2, 1), (2, 2),
     lax.ScatterDimensionNumbers(
         update_window_dims=(), inserted_window_dims=(1,),
         scatter_dims_to_operand_dims=(1,)),
     "dummy test case")
  ]


class LaxTest(jtu.JaxTestCase):
  """Numerical tests for LAX operations - Oracle tests for batching dimensions."""

  @unittest.skipIf(not _GATHER_BATCHING_SUPPORTED,
                   "GatherDimensionNumbers does not support batching dimensions yet")
  @jtu.sample_product(
    [dict(shape=shape, idxs=idxs, dnums=dnums, slice_sizes=slice_sizes)
      for shape, idxs, dnums, slice_sizes in _GATHER_TEST_CASES],
    dtype=lax_test_util.all_dtypes,
  )
  def testGather(self, shape, dtype, idxs, dnums, slice_sizes):
    rng = jtu.rand_default(self.rng())
    rng_idx = jtu.rand_int(self.rng(), high=max(shape))
    rand_idxs = lambda: rng_idx(idxs.shape, idxs.dtype)
    args_maker = lambda: [rng(shape, dtype), rand_idxs()]
    fun = partial(lax.gather, dimension_numbers=dnums, slice_sizes=slice_sizes)
    self._CompileAndCheck(fun, args_maker)

  # These tests are adapted from the corresponding tests in
  # tensorflow/compiler/xla/service/shape_inference_test.cc with slight
  # variations to account for the implicit setting of index_vector_dim in JAX.
  @unittest.skipIf(not _GATHER_BATCHING_SUPPORTED,
                   "GatherDimensionNumbers does not support batching dimensions yet")
  @parameterized.named_parameters(
      {"testcase_name": f"_{testcase_name}", "operand_shape": operand_shape,
       "indices_shape": indices_shape,
       "dimension_numbers": dimension_numbers,
       "slice_sizes": slice_sizes, "msg": msg}
      for (testcase_name, operand_shape, indices_shape, dimension_numbers,
           slice_sizes, msg) in _GATHER_SHAPE_TEST_CASES
  )
  def testGatherShapeCheckingRule(self, operand_shape, indices_shape,
                                  dimension_numbers, slice_sizes, msg):
    """

    Args:
      operand_shape:
      indices_shape:
      dimension_numbers:
      slice_sizes:
      msg:
    """
    operand = np.ones(operand_shape, dtype=np.int32)
    indices = np.ones(indices_shape, dtype=np.int32)

    with self.assertRaisesRegex((TypeError, core.InconclusiveDimensionOperation), msg):
      lax.gather(operand, indices, dimension_numbers, slice_sizes)

  @unittest.skipIf(not _SCATTER_BATCHING_SUPPORTED,
                   "ScatterDimensionNumbers does not support batching dimensions yet")
  @jtu.sample_product(
    [dict(arg_shape=arg_shape, idxs=idxs, update_shape=update_shape,
          dnums=dnums)
      for arg_shape, idxs, update_shape, dnums in _SCATTER_TEST_CASES],
    dtype=lax_test_util.inexact_dtypes,
    mode=["clip", "fill", None],
  )
  def testScatter(self, arg_shape, dtype, idxs, update_shape, dnums, mode):
    rng = jtu.rand_default(self.rng())
    rng_idx = jtu.rand_int(self.rng(), high=max(arg_shape))
    rand_idxs = lambda: rng_idx(idxs.shape, idxs.dtype)
    args_maker = lambda: [rng(arg_shape, dtype), rand_idxs(),
                          rng(update_shape, dtype)]
    fn = lambda x, idxs, y: lax.scatter(
        x, idxs, y, dnums, indices_are_sorted=False, unique_indices=False, mode=mode)
    self._CompileAndCheck(fn, args_maker)

  @unittest.skipIf(not _SCATTER_BATCHING_SUPPORTED,
                   "ScatterDimensionNumbers does not support batching dimensions yet")
  @jtu.sample_product(
    [dict(arg_shape=arg_shape, idxs=idxs, update_shape=update_shape,
          dnums=dnums)
      for arg_shape, idxs, update_shape, dnums in _SCATTER_TEST_CASES],
    dtype=lax_test_util.float_dtypes,
  )
  def testScatter_uint64(self, arg_shape, dtype, idxs, update_shape, dnums):
    rng = jtu.rand_default(self.rng())
    rng_idx = jtu.rand_int(self.rng(), high=max(arg_shape))
    rand_idxs = lambda: rng_idx(idxs.shape, np.uint64)
    args_maker = lambda: [rng(arg_shape, dtype), rand_idxs(),
                          rng(update_shape, dtype)]
    fn = lambda x, idxs, y: lax.scatter(x, idxs, y, dnums,
                                        indices_are_sorted=False,
                                        unique_indices=False)
    self._CompileAndCheck(fn, args_maker)

  @unittest.skipIf(not _SCATTER_BATCHING_SUPPORTED,
                   "ScatterDimensionNumbers does not support batching dimensions yet")
  @jtu.sample_product(
    [dict(arg_shape=arg_shape, idxs=idxs, update_shape=update_shape,
          dnums=dnums)
      for arg_shape, idxs, update_shape, dnums in _SCATTER_TEST_CASES],
    dtype=lax_test_util.float_dtypes,
  )
  def testScatterAdd(self, arg_shape, dtype, idxs, update_shape, dnums):
    rng = jtu.rand_default(self.rng())
    rng_idx = jtu.rand_int(self.rng(), high=max(arg_shape))
    rand_idxs = lambda: rng_idx(idxs.shape, idxs.dtype)
    args_maker = lambda: [rng(arg_shape, dtype), rand_idxs(),
                          rng(update_shape, dtype)]
    fn = lambda x, idxs, y: lax.scatter_add(x, idxs, y, dnums,
                                            indices_are_sorted=False,
                                            unique_indices=False)
    self._CompileAndCheck(fn, args_maker)

  @unittest.skipIf(not _SCATTER_BATCHING_SUPPORTED,
                   "ScatterDimensionNumbers does not support batching dimensions yet")
  @jtu.sample_product(
    [dict(arg_shape=arg_shape, idxs=idxs, update_shape=update_shape,
          dnums=dnums)
      for arg_shape, idxs, update_shape, dnums in _SCATTER_TEST_CASES],
    dtype=lax_test_util.float_dtypes,
  )
  def testScatterMul(self, arg_shape, dtype, idxs, update_shape, dnums):
    rng = jtu.rand_default(self.rng())
    rng_idx = jtu.rand_int(self.rng(), high=max(arg_shape))
    rand_idxs = lambda: rng_idx(idxs.shape, idxs.dtype)
    args_maker = lambda: [rng(arg_shape, dtype), rand_idxs(),
                          rng(update_shape, dtype)]
    fn = lambda x, idxs, y: lax.scatter_mul(x, idxs, y, dnums,
                                            indices_are_sorted=False,
                                            unique_indices=False)
    self._CompileAndCheck(fn, args_maker)

  @unittest.skipIf(not _SCATTER_BATCHING_SUPPORTED,
                   "ScatterDimensionNumbers does not support batching dimensions yet")
  @jtu.sample_product(
    [dict(arg_shape=arg_shape, idxs=idxs, update_shape=update_shape,
          dnums=dnums)
      for arg_shape, idxs, update_shape, dnums in _SCATTER_TEST_CASES],
    dtype=lax_test_util.float_dtypes,
  )
  def testScatterMin(self, arg_shape, dtype, idxs, update_shape, dnums):
    rng = jtu.rand_default(self.rng())
    rng_idx = jtu.rand_int(self.rng(), high=max(arg_shape))
    rand_idxs = lambda: rng_idx(idxs.shape, idxs.dtype)
    args_maker = lambda: [rng(arg_shape, dtype), rand_idxs(),
                          rng(update_shape, dtype)]
    fn = lambda x, idxs, y: lax.scatter_min(x, idxs, y, dnums,
                                            indices_are_sorted=False,
                                            unique_indices=False)
    self._CompileAndCheck(fn, args_maker)

  @unittest.skipIf(not _SCATTER_BATCHING_SUPPORTED,
                   "ScatterDimensionNumbers does not support batching dimensions yet")
  @jtu.sample_product(
    [dict(arg_shape=arg_shape, idxs=idxs, update_shape=update_shape,
          dnums=dnums)
      for arg_shape, idxs, update_shape, dnums in _SCATTER_TEST_CASES],
    dtype=lax_test_util.float_dtypes,
  )
  def testScatterMax(self, arg_shape, dtype, idxs, update_shape, dnums):
    rng = jtu.rand_default(self.rng())
    rng_idx = jtu.rand_int(self.rng(), high=max(arg_shape))
    rand_idxs = lambda: rng_idx(idxs.shape, idxs.dtype)
    args_maker = lambda: [rng(arg_shape, dtype), rand_idxs(),
                          rng(update_shape, dtype)]
    fn = lambda x, idxs, y: lax.scatter_max(x, idxs, y, dnums,
                                            indices_are_sorted=False,
                                            unique_indices=False)
    self._CompileAndCheck(fn, args_maker)

  # These tests are adapted from the corresponding tests in
  # tensorflow/compiler/xla/service/shape_inference_test.cc with slight
  # variations to account for the implicit setting of index_vector_dim in JAX.
  @unittest.skipIf(not _SCATTER_BATCHING_SUPPORTED,
                   "ScatterDimensionNumbers does not support batching dimensions yet")
  @parameterized.named_parameters(
      {"testcase_name": f"_{testcase_name}", "operand_shape": operand_shape,
       "indices_shape": indices_shape, "update_shape": update_shape,
       "dimension_numbers": dimension_numbers,
       "msg": msg}
      for (testcase_name, operand_shape, indices_shape, update_shape,
           dimension_numbers, msg) in _SCATTER_SHAPE_TEST_CASES
  )
  def testScatterShapeCheckingRule(self, operand_shape, indices_shape,
                                   update_shape, dimension_numbers, msg):
    operand = np.ones(operand_shape, dtype=np.int32)
    indices = np.ones(indices_shape, dtype=np.int32)
    updates = np.ones(update_shape, dtype=np.int32)

    with self.assertRaisesRegex((TypeError, core.InconclusiveDimensionOperation), msg):
      lax.scatter_add(operand, indices, updates, dimension_numbers)


if __name__ == '__main__':
  absltest.main(testLoader=jtu.JaxTestLoader())
