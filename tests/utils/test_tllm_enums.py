"""RoutingMethodType must match its C++ counterpart: the bindings pass the raw value."""

import re
from pathlib import Path

from flashinfer.tllm_enums import RoutingMethodType

RUNNER_H = (
    Path(__file__).resolve().parents[2] / "include/flashinfer/trtllm/fused_moe/runner.h"
)


def test_routing_method_type_matches_cpp_enum():
    source = RUNNER_H.read_text()
    body = re.search(r"enum class RoutingMethodType[^{]*\{(.*?)\};", source, re.S)[1]
    cpp_enum = {
        name: int(value)
        for name, value in re.findall(r"^\s*(\w+) = (\d+),", body, re.M)
    }
    assert cpp_enum == {method.name: int(method) for method in RoutingMethodType}


def test_routing_method_type_is_serialized_in_cpp():
    cases = set(
        re.findall(
            r'case RoutingMethodType::(\w+):\s*return "\1";', RUNNER_H.read_text()
        )
    )
    expected = {method.name for method in RoutingMethodType} - {"Unspecified"}
    assert cases == expected
