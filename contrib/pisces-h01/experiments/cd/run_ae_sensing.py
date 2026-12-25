"""Run the coalesced desktop observations and timestamp integration group."""

from . import run_ae_joint as joint


if __name__ == "__main__":
    joint.GROUPS["e-sensing"] = joint.Group(
        ("experiments.cd.native_ae_e_device_event_time.DeviceEventTime",
         "experiments.cd.native_ae_e_focus_and_screen.FocusAndScreen"),
        {"PISCES_AE_E_EVENT_TIME": "e-event-time", "PISCES_AE_E_FOCUS_SCREEN": "e-focus-screen"},
        desktop=True,
    )
    joint.main()
