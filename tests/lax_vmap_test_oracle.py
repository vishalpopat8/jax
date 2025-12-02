# Copyright 2020 The JAX Authors.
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
from typing import Union, cast
import unittest

from absl.testing import absltest

import numpy as np

import jax
import jax.numpy as jnp
from jax import dtypes
from jax import lax

from jax._src import test_util as jtu
from jax._src.internal_test_util import lax_test_util
from jax._src.lax import windowed_reductions as lax_windowed_reductions
from jax._src.lib import xla_client
from jax._src.util import safe_map, safe_zip

jax.config.parse_flags_with_absl()

map, unsafe_map = safe_map, map
zip, unsafe_zip = safe_zip, zip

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
  _GATHER_VMAP_TEST_CASES = [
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
  _GATHER_VMAP_TEST_CASES = [
      ((2, 5), np.array([[[0], [2]]]),
       lax.GatherDimensionNumbers(
           offset_dims=(), collapsed_slice_dims=(1,),
           start_index_map=(1,)),
       (1, 1))
  ]

# Define test cases for scatter operations with batching dimensions
if _SCATTER_BATCHING_SUPPORTED:
  _SCATTER_VMAP_TEST_CASES = [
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
  _SCATTER_VMAP_TEST_CASES = [
      ((2, 5), np.array([[[0], [2]]]), (2, 2),
       lax.ScatterDimensionNumbers(
           update_window_dims=(), inserted_window_dims=(1,),
           scatter_dims_to_operand_dims=(1,)))
  ]


class LaxVmapTest(jtu.JaxTestCase):

  def _CheckBatching(self, op, bdim_size, bdims, shapes, dtypes, rng,
                     rtol=None, atol=None, multiple_results=False):
    batched_shapes = map(partial(lax_test_util.add_bdim, bdim_size), bdims, shapes)
    args = [rng(shape, dtype) for shape, dtype in zip(batched_shapes, dtypes)]
    args_slice = lax_test_util.args_slicer(args, bdims)
    ans = jax.vmap(op, bdims)(*args)
    if bdim_size == 0:
      args = [rng(shape, dtype) for shape, dtype in zip(shapes, dtypes)]
      out = op(*args)
      if not multiple_results:
        expected = np.zeros((0,) + out.shape, out.dtype)
      else:
        expected = [np.zeros((0,) + o.shape, o.dtype) for o in out]
    else:
      outs = [op(*args_slice(i)) for i in range(bdim_size)]
      if not multiple_results:
        expected = np.stack(outs)
      else:
        expected = [np.stack(xs) for xs in zip(*outs)]
    self.assertAllClose(ans, expected, rtol=rtol, atol=atol)

  @unittest.skipIf(not _GATHER_BATCHING_SUPPORTED,
                   "GatherDimensionNumbers does not support batching dimensions yet")
  @jtu.sample_product(
    [dict(shape=shape, idxs=idxs, dnums=dnums, slice_sizes=slice_sizes,
          bdims=bdims)
     for shape, idxs, dnums, slice_sizes in _GATHER_VMAP_TEST_CASES
     for bdims in lax_test_util.all_bdims(shape, idxs.shape)],
    dtype=lax_test_util.all_dtypes
  )
  def testGather(self, shape, dtype, idxs, dnums, slice_sizes, bdims):
    fun = partial(lax.gather, dimension_numbers=dnums, slice_sizes=slice_sizes)
    self._CheckBatching(fun, 0, bdims, [shape, idxs.shape], [dtype, idxs.dtype],
                        jtu.rand_default(self.rng()))
    self._CheckBatching(fun, 5, bdims, [shape, idxs.shape], [dtype, idxs.dtype],
                        jtu.rand_default(self.rng()))

  @unittest.skipIf(not _SCATTER_BATCHING_SUPPORTED,
                   "ScatterDimensionNumbers does not support batching dimensions yet")
  @jtu.sample_product(
    [dict(arg_shape=arg_shape, idxs=idxs, update_shape=update_shape,
          dnums=dnums, bdims=bdims)
      for arg_shape, idxs, update_shape, dnums in _SCATTER_VMAP_TEST_CASES
      for bdims in lax_test_util.all_bdims(arg_shape, idxs.shape, update_shape)],
    dtype=lax_test_util.float_dtypes
  )
  def testScatterAdd(self, arg_shape, dtype, idxs, update_shape, dnums, bdims):
    fun = partial(lax.scatter_add, dimension_numbers=dnums)
    self._CheckBatching(fun, 5, bdims, [arg_shape, idxs.shape, update_shape],
                        [dtype, idxs.dtype, dtype], jtu.rand_default(self.rng()),
                        rtol={np.float16: 5e-3, dtypes.bfloat16: 7e-2})

  @unittest.skipIf(not _SCATTER_BATCHING_SUPPORTED,
                   "ScatterDimensionNumbers does not support batching dimensions yet")
  @jtu.sample_product(
    [dict(arg_shape=arg_shape, idxs=idxs, update_shape=update_shape,
          dnums=dnums, bdims=bdims)
      for arg_shape, idxs, update_shape, dnums in _SCATTER_VMAP_TEST_CASES
      for bdims in lax_test_util.all_bdims(arg_shape, idxs.shape)],
    dtype=lax_test_util.float_dtypes,
  )
  def testScatterApply(self, arg_shape, dtype, idxs, update_shape, dnums, bdims):
    fun = partial(lax.scatter_apply, func=jnp.sin, update_shape=update_shape, dimension_numbers=dnums)
    self._CheckBatching(fun, 5, bdims, [arg_shape, idxs.shape],
                        [dtype, idxs.dtype], jtu.rand_default(self.rng()),
                        rtol={np.float16: 5e-3, dtypes.bfloat16: 7e-2})


if __name__ == '__main__':
  absltest.main(testLoader=jtu.JaxTestLoader())
