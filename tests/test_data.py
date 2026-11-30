"""实例（数据集）的生成、持久化与旧流程兼容性。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from msgrp.core.instance import InstanceError
from msgrp.data import (
    LEGACY_PRODUCTION_HOME,
    InstanceConfig,
    generate_instance,
    instance_to_dict,
    instance_from_dict,
    is_legacy_instance,
    load_instance,
    load_json,
    load_solution,
    save_instance,
)

from .support import LEGACY_INSTANCE, LEGACY_RESULT, temp_dir

LEGACY_CONFIG = dict(
    name="legacy_30",
    seed=42,
    n_groups=5,
    cup_cols=2,
    cup_rows=3,
    part_layout="legacy_uniform",
    field_size=(600.0, 500.0),
    home=LEGACY_PRODUCTION_HOME,
)


class TestInstanceConfig(unittest.TestCase):
    """配置对象的语义。"""

    def test_defaults_are_the_classical_single_cup_model(self) -> None:
        """默认配置必须是"一个零件用 1 个吸盘"的经典模型。

        这是真实的回归护栏：``demand_cups`` 默认值曾被误改成 199，导致所有生成
        实例都因"零件需要 199 个吸盘"而校验失败。
        """
        config = InstanceConfig()
        self.assertEqual(config.demand_cups, 1)
        self.assertEqual(config.cup_cols, 2)
        self.assertEqual(config.cup_rows, 3)
        self.assertEqual(config.n_groups, 5)
        self.assertEqual(config.field_size, (600.0, 500.0))
        self.assertEqual(config.cup_spacing_x, 40.0)

    def test_derived_sizes(self) -> None:
        config = InstanceConfig(n_groups=5, cup_cols=2, cup_rows=3)
        self.assertEqual(config.cups_per_group, 6)
        self.assertEqual(config.total_cups, 30)
        self.assertEqual(config.total_parts, 30)

    def test_round_trip_and_unknown_keys(self) -> None:
        config = InstanceConfig(name="x", n_parts=7, field_size=(10.0, 20.0))
        restored = InstanceConfig.from_dict(config.to_dict())
        self.assertEqual(restored, config)
        with self.assertRaises(ValueError):
            InstanceConfig.from_dict({"name": "x", "typo_key": 1})


class TestGeneration(unittest.TestCase):
    """生成实例的确定性、容量与可行性。"""

    def test_reproducible_from_seed(self) -> None:
        first = generate_instance(InstanceConfig(**{**LEGACY_CONFIG, "part_layout": "numpy_uniform"}))
        second = generate_instance(InstanceConfig(**{**LEGACY_CONFIG, "part_layout": "numpy_uniform"}))
        self.assertTrue(np.array_equal(first.part_positions, second.part_positions))
        self.assertTrue(
            np.allclose(
                np.array([c.offset.position for c in first.cups]),
                np.array([c.offset.position for c in second.cups]),
            )
        )

    def test_capacity_and_validation(self) -> None:
        instance = generate_instance(InstanceConfig(**LEGACY_CONFIG))
        self.assertEqual(instance.n_parts, 30)
        self.assertEqual(instance.n_cups, 30)
        self.assertEqual(instance.group_sizes(), (6, 6, 6, 6, 6))
        self.assertEqual(instance.capacity, 6)
        self.assertEqual(instance.min_rounds, 5)
        self.assertEqual(instance.problems(), [])

    def test_forbidden_rule(self) -> None:
        config = InstanceConfig(
            name="forbidden",
            seed=1,
            n_groups=2,
            cup_cols=2,
            cup_rows=2,
            n_parts=6,
            field_size=(200.0, 200.0),
            forbidden_rule="random",
            forbidden_params={"ratio": 0.1},
        )
        instance = generate_instance(config)
        self.assertEqual(len(instance.forbidden_pairs()), int(round(0.1 * 6 * 8)))
        self.assertFalse(instance.feasible_mask.all())
        self.assertEqual(instance.problems(), [])

    def test_unknown_layout_fails_loudly(self) -> None:
        with self.assertRaises(Exception):
            generate_instance(InstanceConfig(name="bad", cup_layout="does_not_exist"))


class TestSerialisation(unittest.TestCase):
    """原生格式的往返读写与校验。"""

    def test_native_round_trip(self) -> None:
        instance = generate_instance(
            InstanceConfig(
                name="round_trip",
                seed=5,
                n_groups=2,
                cup_cols=2,
                cup_rows=2,
                n_parts=5,
                field_size=(200.0, 200.0),
                forbidden_rule="random",
                forbidden_params={"ratio": 0.05},
            )
        )
        with temp_dir() as directory:
            path = directory / "instance.json"
            save_instance(instance, path)
            restored = load_instance(path)

        self.assertEqual(restored.name, instance.name)
        self.assertTrue(np.allclose(restored.part_positions, instance.part_positions))
        self.assertTrue(
            np.allclose(
                np.array([c.offset.position for c in restored.cups]),
                np.array([c.offset.position for c in instance.cups]),
            )
        )
        self.assertEqual(restored.forbidden_pairs(), instance.forbidden_pairs())
        self.assertEqual(restored.home.position.tolist(), instance.home.position.tolist())

    def test_dict_round_trip_is_stable(self) -> None:
        instance = generate_instance(InstanceConfig(name="stable", seed=2, n_parts=4, n_groups=1))
        payload = instance_to_dict(instance)
        again = instance_from_dict(payload)
        self.assertEqual(instance_to_dict(again)["parts"], payload["parts"])


@unittest.skipUnless(LEGACY_INSTANCE.exists(), "legacy dataset not available")
class TestLegacyCompatibility(unittest.TestCase):
    """旧流程的数据集必须仍可正常使用。"""

    def test_legacy_is_detected_and_loaded(self) -> None:
        raw = load_json(LEGACY_INSTANCE)
        self.assertTrue(is_legacy_instance(raw))
        instance = load_instance(LEGACY_INSTANCE, home=LEGACY_PRODUCTION_HOME)
        self.assertEqual(instance.n_parts, 30)
        self.assertEqual(instance.n_cups, 30)
        self.assertEqual(instance.home.position.tolist(), [-350.0, 0.0, 200.0])
        self.assertEqual(instance.problems(), [])

    def test_regeneration_is_bit_exact(self) -> None:
        legacy = load_instance(LEGACY_INSTANCE, home=LEGACY_PRODUCTION_HOME)
        regenerated = generate_instance(InstanceConfig(**LEGACY_CONFIG))
        np.testing.assert_allclose(
            legacy.part_positions, regenerated.part_positions, rtol=0, atol=1e-12
        )
        np.testing.assert_allclose(
            np.array([c.offset.position for c in legacy.cups]),
            np.array([c.offset.position for c in regenerated.cups]),
            rtol=0,
            atol=1e-12,
        )

    @unittest.skipUnless(LEGACY_RESULT.exists(), "legacy result not available")
    def test_legacy_result_is_readable(self) -> None:
        solution = load_solution(LEGACY_RESULT)
        self.assertEqual(solution.n_rounds, 5)
        self.assertEqual(solution.n_parts, 30)
        self.assertEqual(solution.meta["algorithm"], "vrdabc_hungarian")
        self.assertAlmostEqual(
            sum(r.meta["legacy_cost"] for r in solution.rounds), 6473.355892164276, places=6
        )


class TestInstanceValidation(unittest.TestCase):
    """结构检查必须拒绝不自洽的实例。"""

    def test_duplicate_ids_rejected(self) -> None:
        instance = generate_instance(InstanceConfig(name="dup", seed=1, n_parts=2, n_groups=1))
        instance.parts = (instance.parts[0], instance.parts[0])
        with self.assertRaises(InstanceError):
            instance.validate()

    def test_cup_outside_any_group_rejected(self) -> None:
        instance = generate_instance(InstanceConfig(name="gap", seed=1, n_parts=2, n_groups=2))
        instance.cup_groups = (instance.cup_groups[0],)
        with self.assertRaises(InstanceError):
            instance.validate()


if __name__ == "__main__":
    unittest.main()
