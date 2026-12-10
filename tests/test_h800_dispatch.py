from unittest import TestCase

from scripts.dispatch_h800_fixed_main import exit_code, next_admission, parse_proc_stat


class DispatchTests(TestCase):
    def test_pinned_pending_work_gets_its_card_before_generic_work(self):
        pending = [dict(key="pinned", required_gpu_uuid="g0"), dict(key="generic")]
        inventory = [dict(name="H800", uuid="g0", memory="1", utilization="0"),
                     dict(name="H800", uuid="g2", memory="1", utilization="0")]
        first = next(next_admission(pending, inventory, "H800"))
        self.assertEqual((first[0]["key"], first[1]["uuid"]), ("pinned", "g0"))
        inventory[0]["memory"] = "10000"
        first = next(next_admission(pending, inventory, "H800"))
        self.assertEqual((first[0]["key"], first[1]["uuid"]), ("generic", "g2"))

    def test_no_busy_or_different_class_device_is_admitted(self):
        inventory = [dict(name="A800", uuid="g0", memory="0", utilization="0"),
                     dict(name="H800", uuid="g2", memory="1", utilization="1")]
        self.assertEqual(list(next_admission([dict(key="job")], inventory, "H800")), [])

    def test_exit_status_is_observed_only_from_an_unreaped_child(self):
        fields = ["0"] * 50
        fields[0], fields[1], fields[19], fields[49] = "Z", "123", "456", str(7 << 8)
        row = parse_proc_stat("42 (command with ) spaces) " + " ".join(fields))
        self.assertEqual((row["ppid"], row["start_time"], exit_code(row)), (123, "456", 7))
        row["wait_status"] = 9
        self.assertEqual(exit_code(row), -9)
        row["state"] = "R"
        with self.assertRaisesRegex(ValueError, "live process"):
            exit_code(row)
