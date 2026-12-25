"""Run the previous A–E groups plus the new C and E paired regressions."""

from . import run_ae_joint as joint


if __name__ == "__main__":
    joint.GROUPS.update({
        "c-window": joint.Group(("experiments.cd.native_ae_c_replay_window.ReplayWindow",),
                                {"PISCES_AE_C_WINDOW_EVIDENCE": "c-window"}),
        "e-stop": joint.Group(("experiments.cd.native_ae_e_explicit_stop.DesktopStop",),
                              {"PISCES_AE_E_STOP_EVIDENCE": "e-stop"}, desktop=True),
    })
    joint.main()
