STATE
Complete. Manual profiles and optional seat detection are committed. The release build and both unit suites passed. Physical keyboard and mouse acceptance belongs to the tester. No command is in flight.

## Using keyboard and mouse modes

1. Open F1, turn on **On foot / driving controls**, then restart.
2. Press **F11** to capture keyboard and mouse input.
3. Press **F1** for on foot or **F2** for driving.
4. Press **Shift+F2** to edit the current layout or **Ctrl+F1** to open settings.
5. Press **F12** to release capture.

## Guide bullet

- Enable on-foot and driving controls in F1 and restart. The bindings editor saves edits to `controller-mapper-v2.ini` beside the legacy controls file. It backs up the previous INI before saving. Press F11 to resume capture after reloading a configuration.

## FORK.md paragraph

The optional in-process keyboard and mouse mapper uses the controller-mapper v2 developer's Base and Ground layouts. The F1 editor exposes bindings, mouse response, stick behavior and trigger settings. The mapper retains the legacy controls file. Optional seat detection observes the local player's occupancy and selects the driving layout for a seated player, including a passenger. A manual selection takes precedence for the rest of the launch.

| Switch | Default | Effect |
| --- | --- | --- |
| `VICTORY_KBM_MODES=1` | Off | Enables the Base and Ground layouts, manual shortcuts and editor. Capture starts off. |
| `VICTORY_KBM_AUTO_MODE=1` | Off | With modes enabled, selects a layout from a settled occupancy observation. Unknown keeps the current layout. |

## For the tester

- With modes off, check existing bindings. Enable modes, restart, press F11 and select on foot. Try WASD, mouse look, both mouse buttons, Space, Left Ctrl and Right Alt precision.
- In a vehicle press F2. Try W for accelerator, S for brake, A/D for steering, left mouse for RB and Left Alt+W/S for stick movement.
- Hold a key while switching layouts. Release and press it again. Check for stuck buttons after a switch, loss of focus, F12 and recapture.
- Open Ctrl+F1 and check the displayed layout and capture state. Open Shift+F2, change a binding and adjust sensitivity. Check the saved INI and its backup. Restart and verify the change, the other profile and the legacy bindings.
- On a fresh launch, enable both switches. Enter and leave a vehicle without selecting a layout manually. Then select one manually and verify that it stays selected at the next entry or exit.

## Verification

The GPU suite passed 901 tests with 43 ignored. The HLE suite passed 262 tests with 3 ignored. The release executable's SHA-256 is `9A0529C4341EB675976E4A10C9423E621EF5D7715922BD9402EB2C080B186FB6`.

CELL reported `on_foot` and BOAT reported `in_vehicle`. CELL had full focus and 2.00 shown frames per rendered frame in both windows. Enabled BOAT lost focus in gameplay and the unset baseline lost focus during the camera turn. Performance qualification remains open. The harness restored the original executable and saves after the three runs.

The exposed layouts are Base and Ground, with Right Ctrl for Raw. Manual mode and automatic selection are both off unless enabled. The INI retains the other profile sections. A human has yet to exercise the controls or editor.
