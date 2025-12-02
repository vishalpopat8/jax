# Copyright 2024 The JAX Authors.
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

from jax._src.lib import xla_client as _xc

# Use getattr with defaults to gracefully handle missing attributes in older jaxlib versions
dtype_to_etype = getattr(_xc, 'dtype_to_etype', None)
execute_with_python_values = getattr(_xc, 'execute_with_python_values', None)
get_topology_for_devices = getattr(_xc, 'get_topology_for_devices', None)
heap_profile = getattr(_xc, 'heap_profile', None)
mlir_api_version = getattr(_xc, 'mlir_api_version', None)
ops = getattr(_xc, 'ops', None)
register_custom_call_target = getattr(_xc, 'register_custom_call_target', None)
shape_from_pyval = getattr(_xc, 'shape_from_pyval', None)
ArrayImpl = getattr(_xc, 'ArrayImpl', None)
Client = getattr(_xc, 'Client', None)
CompileOptions = getattr(_xc, 'CompileOptions', None)
Device = getattr(_xc, 'Device', None)
DeviceAssignment = getattr(_xc, 'DeviceAssignment', None)
FftType = getattr(_xc, 'FftType', None)
Frame = getattr(_xc, 'Frame', None)
HloSharding = getattr(_xc, 'HloSharding', None)
OpSharding = getattr(_xc, 'OpSharding', None)
PaddingType = getattr(_xc, 'PaddingType', None)
PrimitiveType = getattr(_xc, 'PrimitiveType', None)
Shape = getattr(_xc, 'Shape', None)
Traceback = getattr(_xc, 'Traceback', None)
XlaBuilder = getattr(_xc, 'XlaBuilder', None)
XlaComputation = getattr(_xc, 'XlaComputation', None)
XlaRuntimeError = getattr(_xc, 'XlaRuntimeError', None)

_deprecations = {
  # Added Aug 5 2024
  "_xla" : (
    "jax.lib.xla_client._xla is deprecated; use jax.lib.xla_extension.",
    _xc._xla
  ),
  "bfloat16" : (
    "jax.lib.xla_client.bfloat16 is deprecated; use ml_dtypes.bfloat16.",
    _xc.bfloat16
  ),
}

import typing as _typing
if _typing.TYPE_CHECKING:
  _xla = _xc._xla
  bfloat16 = _xc.bfloat16
else:
  from jax._src.deprecations import deprecation_getattr as _deprecation_getattr
  __getattr__ = _deprecation_getattr(__name__, _deprecations)
  del _deprecation_getattr
del _typing
del _xc
