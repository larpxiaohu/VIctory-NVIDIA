# stable-v1 — release note (squad `integration`, 30 Nov 2026)

> **Changed after the tag: `VICTORY_WINDOWS_BAR_MB` is OFF again.** The tag `stable-v1` (ac760633) has it at 1024
> in both launchers; the branch head has it at 0 since commit `0bc61f0d` (tag `stable-v1.1` marks this note).
> Why: with 1024 the windows in mapped card memory come on top of the windows' own card room (0.4 to 0.8 GB at the
> peak). In one run of four on the stable-v1 exe the card passed its budget while the world loaded (11,188 MB
> against 11,097) and DLSS frame generation showed no frame for the rest of the run: about 31 fps on screen instead
> of 62. The 8-minute comparison below did not hit it, by luck. The gain measured below (+4 % turning, +8 % in
> gameplay, the card 330 MB fuller) was WITH the setting on, so it does not hold for the branch head; the fixes and
> `VICTORY_ALIAS_DIRECT=1` stay. Runs from now on pass `VICTORY_WINDOWS_BAR_MB=0` explicitly, and a run whose log
> says frame generation showed 0 frames is void for fps on screen.

Files named in this note (`notes\...`, `harness\...`, `runs-integration\...`) are in the archive folder
`E:\vt\archive-20261130\` on the project's PC, not in the repository: the night's notes, the test harness and
run files, and the integration runs' logs, memory samples and screenshots.

## stable-v1.9.15 (2 Dec 2026, 19:50)

v1.9.14 + BLACK GROUND NEAR THE PLAYER ON SAND (a tester's fault, the owner's top priority since 2 Dec 12:50; agent
"sandfix"). THE CAUSE came from a repository the owner pointed at on 2 Dec 18:33, `SmXme/Victory-NVIDIA` (somebody's
own NVIDIA line; read as untrusted data in `E:\vt\untrusted\smxme-20261202\repo.git`, never built or run; the reader's
note is `harvest\smxme.md` in that day's scratchpad). Its README documents it: the terrain's near-layer pixel programs
`7684dd778f02c82f` and `768b3b09838ccf17` write an infinity into some of their unorm targets, which the console
saturates to 1. Our `scrub_nan` (`VICTORY_NAN_SCRUB=1`, on in the launchers since v1.9) wrote 0 instead, and the
terrain program `d4a26c61d22bc186` then wrote a black albedo near the player. So v1.9's own picture fix caused the
fault, and v1.9.9's page-writer wait (the same program hash, the wrong mechanism) could not cure it.
- THE FIX, a hand port of their `0afe2ff`, `36bf183`, `fc18e32` and `1afceb7` (ours: `fcc4af016`, `8cf95a51d`,
  `52f2e6773`, `7a4b9f1c7`): `VICTORY_NAN_SCRUB_ONE=<hash prefixes>` names programs, and
  `VICTORY_NAN_SCRUB_ONE_AS=finite` makes them take a NaN as 0 and an infinity as 65504 of its sign (65024 with the
  HDR clamp on); without `_AS` the named programs get 1.0 (a search aid). Both launchers set the two hashes wherever
  they set the scrub; `-NoPictureFixes` removes them with it.
- PROOF without the game: corpus of 38,232 translations. Switches unset = stable (`362B75E7...`); the scrub alone = a
  fresh v1.9.13 baseline (`92CBB544...`); finite mode changes exactly the two programs, with write marks off and on.
  Tests: shader 377, GPU 862, victory 45.
- RUNS (boat scene; the owner was using the PC, both attempts lost the foreground and one run showed the map): every
  run reached open play with no ERROR line. Rendered play / spin: on 38.59 / 30.51, off (repeat) 38.54 / 31.60, on
  (repeat) 40.21 / 32.84. The shore is the same pale cream off and on.
- NOT VERIFIED: the beach itself (the boat scene does not show the ground near the player): the tester, or the owner
  on foot on a beach, is the proof. Frame generation's 2.00 was seen in one spin window of this exe only.
Tag `stable-v1.9.15` = `446679e24` (the merge of `port/sand-inf` at `bccca4e1f`, which had `stable-v1.9.14` merged in
before its build); exe SHA-256 `98CAE7B7...` (kept as `E:\vt\victory-stable-v1.9.15-98CAE7B7.exe`); zip
`Xiaohu-Victory-Nvidia-v1.9.15.zip`. Way back: the v1.9.14 exe `E:\vt\victory-stable-v1.9.14-6FF1FBEA.exe`, or
`-NoPictureFixes`, or a line `VICTORY_NAN_SCRUB_ONE=` in the settings file. NEW shader key for every program (a
translator source changed): the first start translates again (62 s to the world on the warm-up run here, 53 to 59 s
after it). For a tester on an older zip, `VICTORY_NAN_SCRUB=0` in `victory-settings.txt` tests the cause without a new
build; the line comes out again on v1.9.15.

## stable-v1.9.14 (2 Dec 2026, 18:57)

v1.9.13 + WINDOWS 10 AND RADEON STARTS, made for a tester's PC (Windows 10 22H2, Ryzen 7800X3D, RX 6700 XT) on which
v1.9.10 and v1.9.11 closed within a minute with "0 ERROR lines". Agents: "int13" (the merge and the runs), "guard",
"report2" and the harvest's port agents. Nothing of it has run on Windows 10 or on a Radeon.
- `VICTORY_READ_BOUNCE=1`, set by the PowerShell launcher on Windows older than build 22000 only (`aa52f8fcd`, upstream
  `99f9aa237`, Afutuga): synchronous reads of 64 KiB or more through an aligned buffer of ours, 8 MiB at a time.
  Upstream's case is the nearest match to the tester's symptoms: on a Windows 10 PC with an NVIDIA card the start's
  271 MiB shader database read came back with runs of zeros and the title stopped at its own breakpoint about 2 s in,
  in streaks. So his fault may be Windows 10's and not the Radeon's: NOT proven.
- `VICTORY_COMPILER_GUARD`, automatic on an AMD host card (`602f6899d`, written after whiplash `042f120`, Souzou): a
  near-null fault of the card driver inside a pipeline load or create call on a worker parks that worker, records the
  pipeline in `warm-bad.txt` with an ERROR line (shader hashes, the failing module's name), starts a replacement and
  wakes the callers; only for a fault in a module that is not ours; synchronous builds go to a worker while it is on.
  Three runs on the 4070 with `=1`: no fault 38.93 / 30.67 rendered (play / spin; installed control 39.14 / 31.89), a
  fault made on purpose in loading 38.20 / 32.34, one in open play 38.92 / 30.46: the game kept open play each time.
  A parked worker may keep driver locks.
- `VICTORY_LIST_TWINS_MOVED`, automatic on an AMD host card (`4ee9e4ad9`, upstream `6b2ae8c7a`, RB-404): unaligned raw
  twins of per-list views are moved, not left null. On the 4070 nothing is moved (215 and 213 samples of 0.0).
  `VICTORY_LIST_PRIMARY_MOVED=1` (`29479b65a`, after the same whiplash commit) stays off.
- `VICTORY_WATCH_SKIP_REFUSED=1` in both launchers (`158476525`, upstream `b36fff9e9`, Gabriele Cabrini): 0 / 192 / 302
  queries skipped a frame (start / middle / end of the run); preparing 15.55 / 16.40 ms a frame against 15.95 / 17.40
  for the higher base; frames over 50 ms in the spin 1 against 23 and 22; no error line, same pictures.
- Ported and OFF: `VICTORY_INDIRECT_POOL` (`a55c8f00e`, upstream `e6bda107e`; live buffers do not grow on the boat
  scene: 3,011 -> 2,980 and 3,003 -> 2,982, so nothing to cure there), `VICTORY_FILE_BUFFERED` (`5c1434c71`,
  `5262019b1`; upstream `def7cda6a`, `082c5c367`). XOR texture addresses per axis, unconditional (`d527255ae`,
  upstream `7483a7b84`). OPEN: the one run with FILE_BUFFERED and READ_BOUNCE together reached the world in 40 s
  against 55 and 53; the two are not separated and it is one run (three an arm, alternating, would settle it).
- Scripts: `port/report2` (`ccf709608`, merged as `18d60f162`): a failed start's report prints the layer's own crash
  note of that run (code, module name and offset, eight frames; from the play log or `crashes.log`), the twelve log
  lines before it, six switch values, and verdicts for the title's start-up breakpoint and for a crash record that
  names an untagged title image. The archive's README box now says how the folder is started (a tester had read
  upstream's quick start below the box and looked for a `victory.exe` to download).
int13's runs (boat scene, play / spin rendered a second; all 2.00 shown per rendered, no ERROR line): base 38.65 /
30.34 and 37.96 / 30.30; pool 38.30 / 30.67; watch 38.62 / 32.06; files 38.02 / 30.33 (one 112.5 ms frame in play).
Final runs without / with the guard merged: 36.49 / 29.40 and 37.87 / 30.52, the world after 58 s in both. GPU tests
861 passed, 43 ignored. Tag `stable-v1.9.14` = `4899eaef6` (the merge of `int-1913` at `df0e7a08c`); exe SHA-256
`6FF1FBEA...` (kept as `E:\vt\victory-stable-v1.9.14-6FF1FBEA.exe`); zip `Xiaohu-Victory-Nvidia-v1.9.14.zip`. Way
back: the v1.9.12 exe `E:\vt\victory-stable-v1.9.12-34F437C8.exe` (v1.9.13 had the same exe). Same shader key as
v1.9.11 (no translator source changed).

## stable-v1.9.13 (2 Dec 2026, 18:10)

v1.9.12 + a run report that says why a start failed (scripts only: the exe is v1.9.12's, `34F437C8...`; agent
"report", branch `port/report` at `504212b8a`). Why: three testers' starts failed on 2 Dec and `REPORT.cmd` could say
only "0 minutes, the world not reached, 0 ERROR lines". For a run that did not reach the world or ended with an error
the report now adds the last start-up step the log reached, the last twelve log lines (scrubbed and cut), the host
card and its highest shader model, which helper files are in place (`D3D12Core.dll`, NVIDIA's, AMD's), what the
launcher decided for the card, Windows' crash record for the game near the run's end (module name, code, offset) and
a one-line verdict. `REPORT.cmd` and `PLAY_FRAMEGEN.cmd` set `VICTORY_REPORT_DETAILS=1`. A healthy run's report is
unchanged (19 lines with and without). Checked on four real logs of this PC and with synthetic crash records, under
Windows PowerShell 5.1 and PowerShell 7; the game was not started for it and NO tester's failed start has been
through it yet. Tag `stable-v1.9.13` = the merge at `c420535f0`; zip `Xiaohu-Victory-Nvidia-v1.9.13.zip` (SHA-256
`B2665442...`, public archive commit `81843a1f`, not pushed). Way back: nothing to undo in the exe.

READING A TESTER'S REPORT OR CRASH RECORD (learned the same evening, from a record that was first read wrongly):
1. The exe hash a report prints is the ZIP's exe (built again from the public tree), not the installed one:
   v1.9.10 `A4A22DEE...`, v1.9.11 `E99CACEF...`, v1.9.13 `2AAA4D35...`. The Radeon friend's two reports (RX 6700 XT,
   Windows 10 22H2) carry exactly those two hashes: he did run our exe through our launcher.
2. Every build of ours applies the hang watchdog patch (`crates\victory-game\src\lib.rs`, `always`; ours since 29 Nov),
   so the title image it loads is named `victory-image-b99f876b74d4a77f-p<8 hex>.dll`. Upstream's tip and the whiplash
   snapshot have no such patch and load the untagged `victory-image-b99f876b74d4a77f.dll` on the DLSS path. A crash
   record that names the untagged file is NOT from a build of ours (or it is an old record: a "newest crash that
   mentions victory" query takes any date).
3. The record that arrived (0xc0000005 in the untagged image at `+0xb5a5f8`) is upstream's documented "Crash at
   +0xb5a5f8 on Windows 10" (its `docs/troubleshooting.md`, commit `62eba5035`): Windows 10 without Microsoft's newer
   Direct3D 12 runtime, on a build without the start check. Ours cannot end that way: `require_direct_heaps`
   (`host.rs`, right after the device is made) writes a plain ERROR line and exits with code 3.
4. "0 ERROR lines" does not rule out a failed start: the report counts lines of level ERROR, and an error returned
   from `main` prints `Error: ...` without that word. The v1.9.13 report's tail and verdict do see such lines.
Still unknown: why v1.9.10 and v1.9.11 close within a minute on that Radeon PC. His v1.9.13 report is the next step.

## stable-v1.9.12 (2 Dec 2026, about 17:0x)

v1.9.11 + instruments for slow frames, no change of behaviour (the frame plan's steps 1 to 3; agent "measure").
Both launchers now set `VICTORY_REMAP_WAIT_TOUCHING=count` (the remap waits as before, plus counts of what
touching-only waits would save) and `VICTORY_LONG_FRAME_LINES=1` (one line for a frame over 50 ms with where its time
went, at most four per report interval, and a line a second with the process's CPU, the system's idle time and the
list workers' CPU against wall time). Back-to-back pairs on the boat scene, median of one-second medians, play /
spin: counting off -> on 26.40 -> 26.60 / 33.70 -> 33.15 ms; long-frame lines 25.80 -> 25.95 / 32.95 -> 30.30 ms;
`VICTORY_CARD_TIMES=1` (GPU timestamps) 25.95 -> 27.40 / 30.30 -> 34.15 ms, so it stays opt-in. On the final
candidate the recoverable remap wait was 0.04 ms a frame in play and 3.12 ms in the spin. THE CARD'S SPLIT (boat
spin, 1,285 frames, direct-queue timestamps; gaps between lists and asynchronous queues not counted): the title's
own work 23.58 ms a frame (indirect execution 12.84, dispatch 8.72, draws 1.01, mesh dispatch 0.76, clears and copies
0.25) against the layer's 4.52 ms (send and sync 1.00, clamps 0.98, DLSS 0.89, aliases 0.43, ambient 0.39, texture
readback 0.27, uploads 0.20, compares 0.19, other 0.17). So the plan's step 5 (our own card work) has 1 to 2 ms to
gain there, not 2 to 6; the chase is still unmeasured. Three of the agent's runs were void because Brave, Explorer
and the T3 Code window took the foreground (the owner was using the PC). Tag `stable-v1.9.12` = the merge of
`v1911-measure` at `037142a04`; exe SHA-256 `34F437C8...` (kept as `E:\vt\victory-stable-v1.9.12-34F437C8.exe`); zip
`Xiaohu-Victory-Nvidia-v1.9.12.zip`. Way back: the v1.9.11 exe `E:\vt\victory-stable-v1.9.11-C1E599D6.exe`. Same
shader key as v1.9.11.
## stable-v1.9.11 (2 Dec 2026, 16:27)

v1.9.10 + AMD Radeon cards. A tester's report on v1.9.10: Windows 10 22H2, Ryzen 7 7800X3D, 31.7 GB, Radeon RX 6700 XT
12 GB, mode "Series X 1440, DLSS quality, no frame generation", a run of under a minute, world not reached, 0 ERROR
lines. Two causes addressed, neither seen on a Radeon here (nobody has one). (1) AMD's shader compiler crashes
building pipelines whose buffer size query shares the uniform heap handle the loads use (upstream `66da8aaa9`): on
an RDNA host the size query gets a non-uniform handle of its own (`VICTORY_AMD_SIZE_HANDLE=1`, set by the script
launcher on a Radeon, in both translation keys; commit `414de96a6`). NVIDIA host: corpus byte-identical (38,232
translations, SHA-256 `362B75E7...`). AMD host: 38,222 translate, 10 refused; 104 fail offline DXIL validation with
and without the change, the same lists (fifty mesh shaders over the 32 KiB output limit, two compute programs with
32,772 bytes of shared memory): old. (2) Without DLSS the Series X modes (1, 2, 4, 6) could fail at the first
upscale: on a card without DLSS the script launcher starts every mode with the Series S profile, the title's own
upscaling and no frame generation (Streamline suppresses FSR 3 without DLSS in our line), says so, and fetches AMD's
two pinned FidelityFX files once (commit `9a8dd5a2e`, adapted from upstream `391549183` and `03970cfaf`). Release
check on the 4070: 39.2 / 30.4 rendered (play / spin), 2.00 shown per rendered, 0 ERROR lines; shader tests 375,
victory tests 44; the gpu unit tests were skipped for speed (that crate's code did not change). New shader cache key
(the translator's sources changed). Tag `stable-v1.9.11` = `cff913f63` (the merge of `amd-first` at `9a8dd5a2e`);
exe SHA-256 `C1E599D6...` (kept as `E:\vt\victory-stable-v1.9.11-C1E599D6.exe`); zip
`Xiaohu-Victory-Nvidia-v1.9.11.zip` SHA-256 `8911C49B...`, local public commit `14f8f17f` (not pushed). Way back: the
v1.9.10 exe `E:\vt\victory-stable-v1.9.10-95660C5F.exe`. Other suspects for that tester's failed start, in work: the
Windows 10 shader-database read (upstream `99f9aa237`).
The same afternoon: the HARVEST. Upstream and its fork network are dark since 1 Dec; `origin/main` (`5fabb46ea`) is
1,190 non-merge commits ahead of our line. Fourteen read-only agents judged them all and one ranked them: 30 entries,
a fault table, 27 port batches. Kept at `E:\vt\harvest-20261202\` (`RANKED.md` first). No demonstrated upstream cure
exists for the black beach, the flat van, the paint speckle or the mission-objective rectangle. A second repository
of this family (Ancient-Souzou/Whiplash-Contribution, a Radeon-line snapshot, GPL-3.0-or-later) was read as
untrusted data: `whiplash.md` there.
## stable-v1.9.10 (2 Dec 2026, 14:32)

v1.9.9 + Windows 10 starts. A tester on Windows 10 got "this PC's Direct3D 12 cannot run the translated shaders: they
need Shader Model 6.6 ... (highest shader model here 0x65 ...)": Windows 10's own Direct3D 12 stops at 6.5. The cure,
Microsoft's D3D12 Agility SDK runtime 1.614.1 (`scripts\get-d3d12.ps1`: `D3D12Core.dll` into `D3D12` beside the exe,
checked by pinned SHA-256 values and Microsoft's signature), was offered only by the exe's own launcher, and testers
start through `PLAY_FRAMEGEN.cmd`. Now `scripts\play-foxhound.ps1` fetches it by itself on Windows older than build
22000 when the file is missing (`Initialize-D3D12Runtime`; never stops a start; `-NoD3D12` leaves it out),
`Get-D3D12.cmd` does it by a double-click (port of upstream `03b51ee0f`), the error text in `victory-gpu` names the
cure, and `victory play` says when Windows' own floor is the limit (port of upstream `0e32187a6`). Tested by
simulation: build 19045 fetched the signed 1.614.1.0 once, both hashes passed, a repeat start was silent, a failed
fetch printed the manual way and went on; build 26100 printed nothing and wrote nothing. NOT run on a real Windows 10
PC. The one run of the new exe reached open play with no error line; frame generation was 2.00 in the cutscene and
1.30 / 1.74 in play / spin because the T3 Code window was in front for most of it (the log names it), not the build.
The tester's own way out on v1.9.7, given to the owner: `powershell -ExecutionPolicy Bypass -File scripts\get-d3d12.ps1`
in the build's folder. Tag `stable-v1.9.10` = `b082ff5b5` (the merge of `v1910-d3d12` at `2608cb65c`); exe SHA-256
`95660C5F...` (kept as `E:\vt\victory-stable-v1.9.10-95660C5F.exe`); zip `Xiaohu-Victory-Nvidia-v1.9.10.zip` SHA-256
`002C7DDC...`, local public commit `f1ac86a0` (not pushed). Same shader key as v1.9.8. Way back: the v1.9.9 exe
`E:\vt\victory-stable-v1.9.9-B6F4F0D7.exe`.
## stable-v1.9.9 (2 Dec 2026, 13:46)

v1.9.8 + `VICTORY_VT_WRITE_WAIT=1`, ON in both launchers. The terrain's virtual texture is filled by draws with
`PS_VirtualTextureWrite` (`7684dd778f02c82f`, with `VS_TransformVT`, three RGBA8 targets), once per page. Under
v1.9.1's wait-once rule (33 ms, then dropped until made) that writer was dropped in a run on a young pipeline library
while the page-table updater already ran (its pipeline was made 83.6 ms after its first bind): a page the table calls
present and nobody wrote. Now the writer's pipeline is queued when the title creates it (`early()`), and its draw
waits for the pipeline if it is still not made (`ready()`; log line "waited for the virtual texture writer"). Why: a
TESTER's report of black, glossy ground tiles around the player on a beach ("most of the sand on the map turns
black"). NOT reproduced on this PC: the boat scene's shore stayed pale in every shot on young libraries, with the old
500 ms waiting, and under a 6,656 MB card budget; so the link is an inference, and the tester's version, mode and card
were still unknown when this was written. Final runs, one each: young library 37.9 / 30.0 rendered (play / spin) with
one frame of 426 ms in the spin (a cold compile), warm library 38.4 / 30.5; the writer ready 95 and 114 s before its
first bind, no wait, no drop; 2.00 shown per rendered. Same shader key as v1.9.8. Tag `stable-v1.9.9` = `2c4d33e3d`
(the merge of `v199-sand` at `63b25af33`); exe SHA-256 `B6F4F0D7...` (kept as
`E:\vt\victory-stable-v1.9.9-B6F4F0D7.exe`); zip `Xiaohu-Victory-Nvidia-v1.9.9.zip` SHA-256 `BE80DBF3...`, local
public commit `a45b0a79` (not pushed). Way back: `VICTORY_VT_WRITE_WAIT=0`, or
`E:\vt\victory-stable-v1.9.8-D08EDB1D.exe`. Seen on the way: a dark rectangle at a distant vessel in the boat scene's
spin shots, with and without `VICTORY_LDS_COMMUTE` (so not that switch's doing; not looked into).
## stable-v1.9.8 (2 Dec 2026, 13:19)

v1.9.7 + two picture options in the F1 menu, both OFF by default; no launcher change. WHOLE VEHICLE MESHES
(`VICTORY_WINDOW_REACH_KB=4096`, an existing switch): a mesh's vertex block bound as a root view is read through a
window of its 4 MiB cell plus 2 MiB; a longer block that begins near the cell's end is cut and reads zeros, the likely
cause of a tester's flat, unlit van (not seen on screen here). Cost on the boat scene: windows 3,534 -> 4,640 MB, the
process's private commit 24.88 -> 26.29 GiB median, frame rates inside the spread. PROJECTED DECALS
(`VICTORY_LDS_COMMUTE=1`): a last-resort rule in the LDS analysis (a lane-branch region of one commuting 32-bit atomic
that returns nothing) lets `1f1fbd86759b3da2` (CS_ProjDecalReduceClassification_Scalarized) translate for 32-lane
cards; unset is byte-identical to v1.9.7 over 38,232 translations, set changes exactly that one program. Two runs with
it on: 38.2 / 29.7 rendered (play / spin) against bases 37.9 / 31.6 and 37.4 / 30.2, with six Streamline tag lines in
the cutscene (the signature of the known random start fault); the repeat 33.2 / 27.9 against 37.9 / 30.3 with no tag
line, but another agent was working on the PC beside that run. Its cost is not settled, so it stays off. Also new: a
census of the memory windows on the frame line. New shader cache key (the translator's sources changed): the first
start translates again. Tag `stable-v1.9.8` = `65b7b4d11`; exe SHA-256 `D08EDB1D...` (kept as
`E:\vt\victory-stable-v1.9.8-D08EDB1D.exe`); zip `Xiaohu-Victory-Nvidia-v1.9.8.zip` SHA-256 `734DEBC3...`, local
public commit `32bb828a` (not pushed: the public repository is blocked). Way back:
`E:\vt\victory-stable-v1.9.7-B1B90731.exe`. Release check: the default run 37.9 / 30.3 rendered, 2.00 shown per
rendered, no error line, no frame over 100 ms. Still refused: `6b82bc7d22016cb5` (CS_CollectTriangles_Meshlets).
Open: black ground tiles on a tester's PC (in work for v1.9.9), the night speckle on vehicle paint (probably the
title's own grain at 540 lines).

## stable-v1.9.7 (2 Dec 2026, 10:55)

v1.9.6 + under water lit: `VICTORY_SCATTER_UNDER_WATER=1` (the in-scattering pass `731a39171b568298`, left out above
water by `VICTORY_LEAVE_OUT`, runs while the underwater program `926c46bab3b86bd6` was dispatched in this frame or the
three before) and `VICTORY_LDS_PROOFS=1` (port of upstream `82221d1ac`, PR #1773: `0e366d15868e17bd` and
`5964b734c70b91eb` translate for 32-lane cards; unset byte-identical over 38,232 translations), both ON in the
launchers. The owner's eye, two dives on the boat state: "nice water is mostly fix". New shader cache key. Tag
`stable-v1.9.7` = `d3358272c`; exe `B1B90731...`; zip SHA-256 `593FBFEE...`, local public commit `5ed55a59`.

## stable-v1.9.6 (2 Dec 2026, 09:02)

v1.9.5 + SMOOTH 60, an F1 option that is OFF by default: `VICTORY_REFLEX_FPS=60` sets NVIDIA's Reflex limiter only
while frame generation is on; it counts the frames shown (30 rendered, doubled), and with it set the swap chain takes
no tearing. A tester reported on 2 Dec that it "works very well". Tag `stable-v1.9.6` = `0371e85bd`; exe
`585CA519...`; zip SHA-256 `E2A95A4C...`, local public commit `2344d9e8`.

## stable-v1.9.5 (2 Dec 2026, 07:56)

v1.9.4 + mode 7 LOW SPEC (8 GB cards) in `PLAY_FRAMEGEN.cmd` (Series S, DLSS Performance, frame generation,
`-Card8GB`) and the 8 GB profile filled (`VICTORY_TEXTURE_ROOM_PERCENT=80`, `VICTORY_WINDOWS_BAR_MB=0`; on by itself
under 10 GB of card memory). Evidence: one run on the 12 GB card with the budget capped at 6,656 MB (6.9 GB in use,
frame generation 38 -> 76 shown). Never run on a real 8 GB card. Tag `stable-v1.9.5` = `1d22b00ee`; exe
`61128163...`; zip SHA-256 `69595032...`, local public commit `fec5c3d2`.
## stable-v1.9.4 (2 Dec 2026, 07:28)

v1.9.3 + the focus fix (lead110): the game reads the real system foreground (`VICTORY_FOCUS_REAL=1`; the log and the
notice are right from the first frame and name the program in front) and brings its window in front once at start
when its own launcher's console is there (`VICTORY_FRONT_AT_START=1`); + the F1 SAVE AND RESTART without a console
window (lead17). **The token fix is OFF again** (`VICTORY_SL_TOKEN_AHEAD` unset, the owner's choice, 2 Dec 07:05):
it measured clean at the screen in v1.9.3 (PresentMon 0.6 % / 0.4 % / CV 0.36) and was turned off after his own
comparison, so frame generation is back to two frame numbers and the old start fault (about 3 loads in 100; a restart
cures it) is knowingly back. Off switches in the build: `VICTORY_PAD_TAKES_FRONT` (a pad press brings the game in
front; off, untested at the bench) and `VICTORY_REMAP_WAIT_TOUCHING` (off: it removes a 3.4-3.7 ms a frame wait in burst
seconds, measured three times, and moved no frame number on any scene we can script because the card is 90-93 % busy
there); a check word per evidence-file record. Tag `stable-v1.9.4` = `bb4e7ccf`; exe SHA256
`994D69EEFC1E003FFB95EFD0BFCA19344A436F22C9868B949F22207599EFE896`; same shader key as v1.9.3. Check on the candidate
(0117EEB9, warm cache): an owner-style start with a browser in front (left behind correctly, 2x one second after the
game came in front, 0 driver events); one real F1 SAVE AND RESTART (no console, the game in front at the first try, 5 s
after); a killed restarted game wrote its line and showed no box. NOT run on the final build (the owner was at the
desk): the second restart, the click test, the console start, the failing start's box. Way back
`E:\vt\victory-stable-v1.9.3-5EBD5D87.exe`; `VICTORY_SL_TOKEN_AHEAD='1'` turns the token fix back on.

## stable-v1.9.3 (2 Dec 2026, 05:58)

v1.9.2 + the Streamline token fix A: `VICTORY_SL_TOKEN_AHEAD=1` alone in both launchers (lead110; `VICTORY_SL_ONE_TOKEN`,
`_DLSS_STEER`, `_SIM_AT_PRESENT`, `_GAP_START` unset): one token per frame with the old marker timing, so the missing-tag
clash cannot come (forced on Streamline's ring of 32: 24 tag lines without, 0 with), and at the screen like two counters
(PresentMon spin: 0.6 % back-to-back, 0.4 % early real frames, CV 0.36; the shared token was 8.9 % / 21.9 % / 0.62). Rider:
`VICTORY_PRELOAD_USED=1` (lead17; a manual or F1 preload builds only the pipelines earlier runs drew with). Tag
`stable-v1.9.3` = `f97baa02`; exe SHA256 `5EBD5D87D2E31F9804F6E6A365263A64F7B2E4EE3DBA1A4E0DCEB21BE16A5C6E`; same shader key as
v1.9.2. Check (warm cache): 2.00 shown a present, 0 tag lines, 0 frames over 1 s, world at 52 s. In a log: A's switch-on
line should say at_present and out_of_order near 0. Off: `VICTORY_SL_TOKEN_AHEAD='0'`; way back `E:\vt\victory-stable-v1.9.2-E65E7AF1.exe`.

## stable-v1.9.2 (2 Dec 2026, 02:54)

v1.9.1 + the trees: `VICTORY_TREE_CULL=1` in both launchers (lead15, after upstream 24556e2b5): palms and mangroves
that were missing are drawn. Tag `stable-v1.9.2` = `d83465a4`; owner's exe SHA256 `E65E7AF1872612E8FD23748DCC27ED777DC0D15B2690E1A8B104C52ADF4E443A`.
**A new shader key:** the first start re-translates (the test squad: about 3,400 shaders, world at 52 s). Cost: outdoor
cutscenes 30.1 against 32.0 frames a second, +205 MB card memory; play the same. Check: frame generation 2.00, 0 tag
lines, 0 frames over 1 s, palms and mangroves at the shore. Off: `VICTORY_TREE_CULL='0'`; way back `E:\vt\victory-stable-v1.9.1-934146A7.exe`.

## stable-v1.9.1 (2 Dec 2026, 00:49)

**What it is.** v1.9 without its texture flicker, without the half-second freezes while a pipeline compiles, and
without the stutter the owner saw from v1.8.3 on; plus a notice when frame generation is paused, two tester bug
fixes, a launcher check for AVX2 and an evidence file (off). A local install only. Tag `stable-v1.9.1` = `8b3a8c8a`
(branch `v1.9.1-rel`); owner's exe SHA256 `934146A72B78E39F623B5033F9902D8BFF733EE2A456EB742235411044C7E9DE`. The shader translator and `Cargo.lock` are unchanged: **the
same shader key as v1.9**, so the owner's translated shaders and pipeline library stay valid (no first-start
translation). Not in it: the pool change `VICTORY_POOL_SOFT` (closed; v1.8.4 was cancelled) and the loading-hold
port (for a later release).
- **No texture flicker: `VICTORY_KEEP_SHOWN` unset again** (as before v1.9): a texture slot rewritten with another
  texture keeps the old texture until the upload lands. v1.9's `checked` showed the neutral texture instead, about
  250 times a second, which flickered in the owner's play (38,899 in about 3.5 minutes). The `VICTORY_KEEP_SHOWN=`
  line put into the settings file on 1 Dec is no longer needed. Back to v1.9's way: `VICTORY_KEEP_SHOWN='checked'`.
- **No half-second freezes while a pipeline compiles** (lead18, the overseer): `VICTORY_PIPELINE_WAIT_ONCE=1` +
  `VICTORY_PIPELINE_WAIT_MS=33`. Before, a draw whose pipeline the driver was still making waited up to 500 ms in
  every frame until it was made: on a small pipeline library one 9 s compile gave 7 frames of about half a second.
  Now the draw waits at most 33 ms, in the first frame only, and is left out until its pipeline is there. **What
  changes in play:** an object whose pipeline is still compiling appears a moment late instead of freezing the game.
  It matters most on a new install or after a shader-key change; on the owner's full library (about 1 GB) half-second
  frames were already rare (v1.9: 1 in 188 s and 1 in 800 s of his play). Off: unset both, or `'0'` and `'500'`.
- **The stutter the owner saw from v1.8.3 on: `VICTORY_SL_ONE_TOKEN` is no longer set** (the owner's eye, 2 Dec
  ~00:17-00:30). On the v1.9.1 candidate at 720 / quality, window in front and frame generation at 2x both times:
  with it off "yeah thats it", with it on "stuttering is back". Our counters do not see it: 76 shown / 38 rendered a
  second both times, 0 tag failures both, frames over 50 ms even more with it off (1.58 against 0.72 a second). What
  he sees is in how frames are presented, which no line of ours measures; the real fix is open (lead110). Without it
  the Streamline mode it was made for (missing tags, one shown frame per present, 2 of 3 test starts before v1.8.3)
  can come back at a start: it came in 0 of 6 quick starts (2 Dec 00:50-00:58, the test squad: 0 tag lines, 2.00 shown a present in front after a 1-2 s ramp). If a start judders from its first second,
  restart. The rescue stays unset. On again: `VICTORY_SL_ONE_TOKEN='1'`.
- **A notice when frame generation is paused by a lost focus** (lead110, `VICTORY_FG_FOCUS_NOTICE`, on): frame
  generation shows no frames of its own while the game window is not in front (the pad still plays). When a second
  shows under 1.5 frames a present with the window not in front, the screen says FRAME GENERATION PAUSED / CLICK THE
  GAME WINDOW TO RESUME IT, and the caption says it too. The caption now also shows the frames shown, e.g.
  "52 fps (shown 78 fps)". Off: `'0'`.
- **Two tester bugs fixed** (lead17): a bindings or settings file saved with a byte-order mark no longer loses its
  first line; F1's SAVE AND RESTART keeps the launcher's options and `-More`, and the switches the menu saved win
  over `-More` (an empty value there = off). No switch. Left for later: `victory play --set` over the menu at a
  restart.
- **A launcher check for AVX2** (lead18, `scripts\cpu-check.ps1`, run by both PowerShell launchers): the exe needs a
  processor with AVX2 (2013 on); without it the launcher says so and does not start the exe, instead of the exe
  stopping at its first instruction. An answer it cannot get never blocks. Off: `VICTORY_SKIP_CPU_CHECK=1`.
- **`VICTORY_LAST_FILE`** (lead17, off): `'1'` writes `logs\victory-last-<time>-<pid>.txt` (16 KB, readable) with the last submissions,
  every 250 ms, written through to disk, for a card stop that hangs the PC (0.34 µs a frame). Test runs set it.
All through `play-foxhound.ps1 -More @{...}`.

**Measured:**
- Release check: PASS (the test squad, exe 78ACA748 of the same code, on a copy of the owner's library (loaded 1,063 MB), bed state, 20 s + 60 s spin, then a real F1 SAVE AND RESTART): 0 driver events, 0 "Failed to find global tag" lines in both starts, frame generation 2.00 shown a present in front, the wait limit at 33 ms (one pipeline dropped without waiting), the caption's "(shown N fps ...)" seen, the restart's settings identical to the first start's, the evidence file written and readable.
- Pipeline wait (P1, vram's bed / cell spin, v1.9 on its own 46.8 MB library, against the same without the two):
  frames over 100 ms 7 -> 1, longest 519 -> 103 ms, frames over 50 ms 41 -> 32, rendered 35.4 -> 37.3 a second;
  draws left out without a host pipeline 3,838 against 3,941; one pipeline "dropped without waiting"; nothing
  visibly missing in five spin shots.
- v1.9 against v1.8.2 on equal libraries (bed spin, each on a copy of the owner's library): frames over 50 ms 7
  against 22, rendered 36.7 against 35.6, longest 131 against 86 ms. The first bed runs had v1.8.2 on a copy of his
  1 GB library and v1.9 on a 45 MB one made that evening: the 494-519 ms frames were that, not v1.8.3. v1.8.3's four
  switches off on a near-empty library kept the 516 ms frame; `VICTORY_GPU_RO_PLAN` flipped in-run made no
  difference; the remaps were alike at like load (4.9 against 5.0 ms a remap). Rule since: every arm of a build
  comparison runs on a cache copied from the same source, and every result line states the pipeline library's
  loaded size.
- Unit tests: the candidate before the one-token commit (exe 0F3AE907) 1,570 passed, 0 failed, 59 ignored; at the release commit the launcher's 38 / 0 and 2 / 0.
- **Open question, not a regression:** in that check the spin was much rougher by our counters than B3 (v1.9 with the
  token on, the same cache source): 184 frames over 50 ms against 7, 82 % against 8 % of seconds with one, median
  spread 34.5 against 16.4 ms, card busy 78 against 90 %; no frame over 100 ms (B3 one, 131 ms). The only setting
  differences: the token unset, the pipeline wait, the evidence file. It is the same pattern as in the owner's own
  pair (token off 1.58 frames over 50 ms a second, on 0.72), and the token-off side is the one he calls smooth. The
  overseer's reading, to be proven by a PresentMon pair (lead110): with two counters frame generation paces its
  frames inside our present call, so our thread's intervals look long while the screen gets an even cadence; with one
  token it returns at once and our numbers look clean while the screen does not. Our "frame times" line measures our
  thread, not the screen.

**The way back.** `E:\vt\victory-stable-v1.9-52A36696.exe` (stable-v1.9; the same shader key, so no first-start
translation), or any line above back through `play-foxhound.ps1 -More @{...}`.

## stable-v1.9 (1 Dec 2026, 21:56)

**What it is.** v1.8.3 with the picture fixes on by default, three launcher settings, the indirect range check, and
the frame-generation rescue no longer set. A local install only. Tag `stable-v1.9` = `eb5cfe1a` on
`overnight-tuning` (`v19-pictures` 3bfc3bc3 and `v19-rescue-off` 31f06392 merged on 51f1ce4b); owner's exe SHA256
`52A366969B510F9C1EEE355F986F9E68E9B3FC4768C641A7E90A397F79E6657A`. `Cargo.lock` is unchanged. Not in it: the pool
change `VICTORY_POOL_SOFT` (v1.8.4 was cancelled; see TRIED.md).
**The shader key CHANGES** (the picture fixes are keys of the shader cache): the first start translates the shaders
again, about a minute to the world; `-NoPictureFixes` returns to v1.8.3's key.
  Correction (2 Dec): the shaders it changes are translated, and their pipelines made, at first sight in play, not all at the first start; until the pipeline library holds them, a new sight can cost a long frame (up to half a second a frame on a small library; v1.9.1's pipeline wait limit ends that).
- **Picture fixes on** (lead15): `VICTORY_BVH_MISS=1` (no garbage light from unbuilt ray structures: no purple
  plants), `VICTORY_NAN_SCRUB=1` (no black blobs), and the white-dot fix `VICTORY_BVH_MISS_SHADE=1` (shadow rays
  answered as occluded under the misses: no grid of white dots in shade; after upstream 8e53c2c5). Off: the launcher's
  `-NoPictureFixes` (or `--no-picture-fixes`) leaves all three unset.
- **`VICTORY_KEEP_SHOWN=checked`** (after upstream 4e77a5c5): a texture slot rewritten with another texture keeps
  what it showed, checked. Off: `'1'` or unset. **It flickers in real play:** the owner reported textures flickering
  on v1.9 (1 Dec 22:26); his session's log has 38,899 moved slots shown neutral in about 3.5 minutes (v1.9's check
  runs: 95,000 and 75,600, about 250 a second). Screenshots 5 s apart could not show one-frame neutral flashes.
  Taken out again in v1.9.1; until then `VICTORY_KEEP_SHOWN=` (empty) in the settings file turns it off.
- **`VICTORY_DSTORAGE_WORKERS=4` + `VICTORY_DSTORAGE_PRIORITY=0`** (after upstream PR #4639): four streaming workers at
  normal priority. Two boat pairs: the spin had fewer frames over 50 ms (108 -> 91, 136 -> 54). Off: unset both.
- **`VICTORY_INDIRECT_RANGE=1`** (lead17; two upstream commits): indirect argument and count ranges kept inside the
  buffers the call names; a call past its buffer's end is dropped. Off: `'0'`.
- **The frame-generation rescue is no longer set** (lead17): with the one-token fix the mode came 0 times in 52
  switch-ons, and the rescue ended 0 of 4 real modes while each cycle cost ~90 generated frames. The code stays.
  `VICTORY_FG_RESCUE='1'` turns it back on.
- **`-LowWaterLight`** (opt-in, `--low-water-light`): sets `VICTORY_WATER_LIGHT=0`; the default is unchanged.

**Measured:**
- Release check (the test squad, exe D9B3010E of the same code, on its own cache; boat 180 s of play + spin, then the
  restart with the shore shots; driver watch on): PASS. 0 faults, 0 driver events, no frame over 1 s after the
  world; card-wins 0; the planner active with 0 differences; the indirect range check dropped only first-sight calls
  at load; pictures right on the sunlit shore and open water (no white dots, black blobs or purple plants).
- Frames over 50 ms in play: 7 on the standard path (run 2) against v1.8.3's 18. Run 1's 52 came on a late-start
  path (play 66 s later than any v1.8.3 run): one run, not like v1.8.4's stretch.
- Frames rendered a second in play 36.3 / 36.5 against v1.8.3's 37.8 / 38.2: level or about 1 frame a second lower,
  not settled (inside the day's spread).
- Unit tests at the release commit: all pass (1,551 passed, 0 failed; victory-gpu 754 / 0 / 43, victory-shader
  360 / 0 / 8, the launcher's 34 / 0).

**The way back.** `E:\vt\victory-stable-v1.8.3-7E3503A9.exe` (stable-v1.8.3), or any line above off on its own.

## stable-v1.8.3 (1 Dec 2026, 19:19)

**What it is.** v1.8.2 with four changes, each on in both launchers and each with its own off line. Tag
`stable-v1.8.3` = `c42c51b3` on `overnight-tuning`; owner's exe SHA256
`7E3503A981825BE004F62DBBB6E98F4AF85C05E7DD33F5B934F99F3CB21F1E6E`. `Cargo.lock` is unchanged.
**The shader key CHANGES** (the write marks are in the translator): the first start translates the shaders again,
about a minute to the world with the owner's cache; later starts as before.
  Correction (2 Dec): the shaders it changes are translated, and their pipelines made, at first sight in play, not all at the first start; until the pipeline library holds them, a new sight can cost a long frame (up to half a second a frame on a small library; v1.9.1's pipeline wait limit ends that).
- **Write marks** (lead18, `v183-marks` 0dbc77aa): translated shaders mark the pieces their buffer stores touch, and
  the compare after a submission looks only at marked pieces. Heavy test scene: compare 4.45 -> 0.33 ms a frame,
  all card intervals 3.3 ms a frame less; the cell 0.98 -> 0.17 ms. The audit found 0 lost writes in 49 M honoured
  pieces; the check missed 0. Off: `VICTORY_WRITE_MARKS='0'` and `VICTORY_MARKS_HONOUR='0'` (honour alone off: every
  declared range compared again).
- **Title wins** (lead18, `v183-titlewins` b3cfc565): where the card and the title both wrote the same bytes since the
  last landing, the title's bytes are kept when the card's copy lands. Card-over-title bytes 0 against 74.8 MB without
  it. Off: `VICTORY_LAND_TITLE_WINS='0'`.
- **One frame token per frame** (lead17, `v183-one-token` dec1f4ef): DLSS and frame generation share the title
  frame's Streamline token. With it the Streamline mode of the earlier notes came in 0 of 6 boat starts, without it
  in 2 of 3. The rescue stays on as a net. Off: `VICTORY_SL_ONE_TOKEN='0'`.
- **Read-only memory out of the planner** (lead17, RO plan): title memory read-only for the card is left out of the
  planner's read test for fills only (still compared and merged); the first difference found turns it off for the
  run. In-run A/B: planning -36 %, 0 differences in 3 runs. Off: `VICTORY_GPU_RO_PLAN='0'`. (The read-only skip of
  v1.8, `VICTORY_GPU_RO_SKIP`, stays unset.)
All through `play-foxhound.ps1 -More @{...}`.

**Measured:**
- Release check (the test squad, exe 6079B6D9 of the same code, on a copy of the cache; boat, 30 s cutscene, 180 s
  of play, 60 s spin; run 1 everything on, run 2 the same with title wins off): PASS. 0 faults, 0 frames over 1 s
  after the world in either run; card-wins 0 with title wins on; the planner active in all 72 of its 5 s lines per
  run, 0 difference lines; 0 Streamline tag lines; pictures right.
- Title wins on vs off: frames over 50 ms 9 vs 4 in play, 9 vs 14 in the spin (18 against 18); medians 26.4 / 26.1 ms,
  p99 26.8 / 26.6 ms; every frame under 115 ms. The timing is a wash.
- The palm beside the shore's dead tree (the earlier notes): none in 3 of 3 views with title wins on; there in 2 of
  2 with it off. It comes and goes on earlier builds too, without the marks; it is not a v1.8.3 change.
- Unit tests at the release commit: all pass (1,541 passed, 0 failed; the old size check passes again now that
  `lower.rs` is under the limit; victory-gpu 748 / 0 / 43, the launcher's 32 / 0).

**The ways back.** `E:\vt\victory-stable-v1.8.2-1DD5329E.exe` (stable-v1.8.2; its own shader key, so a first start
of about a minute again), or any switch above off on its own.

## stable-v1.8.2 (1 Dec 2026, 16:09)

**What it is.** v1.8.1 with three changes. Tag `stable-v1.8.2` = `17410642` on `overnight-tuning`; owner's exe
SHA256 `1DD5329E635028A551FD38EB876F9C4F28E5F42A8BA1E06A9EAFB21A49CB1498`. The shader translation and `Cargo.lock`
are unchanged, so the shader cache stays valid.
- **The world-entry freeze** (lead15, `v182-load-on` 1d9e5e45): upload buffers are no longer waited for to be
  resident (`VICTORY_WAIT_RESIDENT_UPLOADS=0`; they are made resident with their creation), and a submission's sends
  go in reusable chunks (`VICTORY_SEND_CHUNKS=1`); both in the launchers. The test squad's load check: world-entry
  frame 1.64 / 1.71 s, no frame over 1 s. (`VICTORY_WAIT_RESIDENT=textures` was tried on top and left out: frames over
  50 ms in play 10 -> 22, longest 158 -> 275 ms.)
- **A longer frame-generation rescue** (lead17): a cycle of two attempts, frame generation held off 0.5 s, then 2 s;
  held presents take the no-scene path and still mark the scene presented. Forced holds of 0.5 s and 2 s came back
  to 2.00x; a run without the mode had no false fire.
- **A log line of spares** (lead15, `v19-spare-count`): every 5 s, the spares the trims let go and the copy sources
  not found spare. Logging only.

**Measured:**
- Release check (the test squad, exe 8004B450 of the same code; boat, 180 s of play + 60 s spin, a forced 2 s hold
  in play, then a restart): both runs alive, no stop, no frame over 1 s after the world. The shore shot has no palm;
  the forced 2 s hold was clean, the hold shots without a black frame. Settings read back (UPLOADS=0, SEND_CHUNKS=1,
  FG_RESCUE=1, ASK_FIRST=1, no GPU_RO_SKIP).
- **Open item:** in the first run the Streamline mode came at the world (24 tag lines); the rescue fired twice
  (0.5 s, then 2 s) and did NOT end it; the cutscene's end did, after 38 s with generated frames lost. The restart had
  no mode. Even the longer rescue has not ended the mode in its real cases so far.
- Unit tests at the release commit: all pass but the old size check on `lower.rs` (1,474 passed; victory-gpu
  692 / 0 / 43, the launcher's 32 / 0).

**Left out: write marks** (lead18, `v182-marks` 0dbc77aa, kept as a branch). Built on this release and checked
short, it drew the palm beside the shore's dead tree again (the base build at the same shot: none; the read-only skip
was off in both), so the owner's order was to ship without it. They would also have changed the shader key.

**The ways back.** `E:\vt\victory-stable-v1.8.1-98D10446.exe` (stable-v1.8.1) and the older copies; or
`VICTORY_WAIT_RESIDENT_UPLOADS` / `VICTORY_SEND_CHUNKS` set back through `play-foxhound.ps1 -More @{...}`.

## stable-v1.8.1 (1 Dec 2026, 13:19)

**What it is.** v1.8 with the read-only skip OFF again: the launchers no longer set `VICTORY_GPU_RO_SKIP` (and
`play.rs`'s test checks that it is unset). `VICTORY_ASK_FIRST=1` stays, so the game side is v1.7.3 + ASK_FIRST,
which ran clean in lead18's run l18-n. One launcher commit; no game code changed. Tag `stable-v1.8.1` = `52cb4f5a` on
`overnight-tuning`; owner's exe SHA256 `98D10446E68443984BD332CFFCFE50E6E1A6E9734EA3EADE99C64662CE047DDA`; the
shader cache stays valid.

**Why.** In v1.8's release check a palm tree stood where the shore's dead tree is, in the spin shots; none of 12
earlier shots of that spot showed it. One pair then (the test squad's l18-s; the "on" side is the release check's
run): the palm shows with the skip on and not with it off. So the skip very likely makes the title draw wrong
geometry. A run with the skip on (13:11-13:16) also had 1-4 s frames all through play while the PC paged hard (the
owner's PC froze). The skip's code stays in the build, off, for study (`VICTORY_GPU_RO_SKIP=1` turns it on).

**Checked:** the launcher's tests (32 / 0, 2 / 0) and the build. No game run (the owner was using the PC); the
settings it runs with are v1.7.3's plus ASK_FIRST, already run clean.

**The ways back.** `E:\vt\victory-stable-v1.8-AD4D24CE.exe` (stable-v1.8, with the skip: not advised) and
`E:\vt\victory-stable-v1.7.3-0E2D6AD0.exe` (stable-v1.7.3).

## stable-v1.8 (1 Dec 2026, 12:38)

> **Replaced by v1.8.1 the same day:** with the read-only skip on, the title drew a palm tree where the shore's dead
> tree stands (see v1.8.1). Do not use v1.8's exe.

**What it is.** v1.7.3 with two changes to how the title's memory is watched, both on in the launchers. Tag
`stable-v1.8` = `19eb0de3` on `overnight-tuning` (`v18-candidate-173-ro` 83f7a126 merged); owner's exe SHA256
`AD4D24CE837DFDE46F3C87DBB5A7B736990634978B837BE3CB4DB2C28AAA31ED`. The shader translation and `Cargo.lock` are
unchanged, so the shader cache stays valid.
- **`VICTORY_ASK_FIRST=1`, made exact** (lead18): what lands in the card's copy the direct way is noted in the
  journal only after its bytes are in, and read-backs, texture copy-backs and merges without the land switch are
  noted too, so asking Windows which pages changed is skipped only where that is safe. `0` turns it off.
- **The read-only skip, `VICTORY_GPU_RO_SKIP=1`** (lead17): title memory that the frame's shaders only read (from
  their write declarations) is not copied back as if the card had written it. `VICTORY_GPU_RO_CHECK` (off) checks
  it. `0` turns it off.
- In the build but off: `VICTORY_ASK_AHEAD` (the next submission's asking made while this one ends; no gain measured).

**Measured:**
- ASK_FIRST: asking 0.24-0.42 ms less a frame (bed pair; one cell pair showed -1.1 ms preparing).
- Read-only skip (in-run pair on the heavy scene): fills 6,308 -> 1,475 a frame, planning 1.8-1.9 ms less,
  preparing 0.9 ms less; pictures right in gameplay and the spin; frames over 50 ms inside the spread. In the counts
  before it, 70 % of fills were wholly read-only.
- Release check (the test squad, exe EA66B15D of the same code; boat, 180 s of play + 60 s spin, then a restart):
  PASS on every criterion. No stall, device removal, driver error or "no progress"; no frame over 1 s in play;
  frame generation 2.00 (36.2 / 72.3 frames a second in play, 30.2 / 60.5 in the spin); the restart reached
  gameplay (world at 54 s, 40.0 / 79.8); pictures right (boat on water, shore, sky).
- Unit tests at the release commit: all pass but the old size check on `lower.rs` (1,462 passed; victory-gpu
  680 / 0 / 43, victory-hle 227 / 0 / 3, the launcher's 32 / 0).

**Not covered by the picture checks:** water up close (and a boat's wake), particles, mirror and puddle
reflections, flicker over time. These are where a wrong read-only skip would show first.

**Open item (not brought by v1.8):** the frame-generation rescue met its first real case in v1.8's release check
and did not end the mode. The Streamline mode came in the cutscene after the world (34 tag lines, 30 s); the rescue
fired and logged "it did not end the mode" (one present off is too short); the mode ended at the next ~2 s
frame-generation off stretch. v1.7.2 and v1.7.3 have the same limit. A longer switch-off is being made for v1.8.1.

**The ways back.** `E:\vt\victory-stable-v1.7.3-0E2D6AD0.exe` (stable-v1.7.3) and
`E:\vt\victory-stable-v1.7.2-4EC554FB.exe` (stable-v1.7.2), over `<main checkout>\target\release\victory.exe` for
one session; or `VICTORY_GPU_RO_SKIP=0` / `VICTORY_ASK_FIRST=0` through `play-foxhound.ps1 -More @{...}`.

## stable-v1.7.3 (1 Dec 2026, 10:43)

**What it is.** v1.7.2 with the host's three spare-buffer settings back to the exe's defaults, as in v1.4: the
launchers no longer set `VICTORY_BUFFERS_AHEAD=512`, `VICTORY_EXACT_POOL_MB=64` and `VICTORY_SEND_SPARE_MB=128`.
The three card-budget settings stay (`VICTORY_POOL_SMALL=1`, `VICTORY_POOL_SMALL_APART=1`,
`VICTORY_FIRST_UPLOAD_UNDER_BUDGET_MB=512`), as do `VICTORY_SLOTS_TOGETHER=1` and `VICTORY_FG_RESCUE=1`. Launcher
only (`play.rs`'s table, which is in the exe, and `play-foxhound.ps1`); no game code changed. Tag `stable-v1.7.3` =
`26cbea14` on `overnight-tuning` (`v173-spares-v14` 2d57f497 merged); owner's exe SHA256
`0E2D6AD0451269349916FDD04B3739646FB4FFD621C0442FC31F19FB22D5EB4B`; the shader cache stays valid.

**Why** (lead15). In the owner's heavy area (50-100 MB of copies a frame) v1.7.2 was more uneven than with v1.5's six
memory settings off (one run each, 60 s windows: 76 % vs 53 % of seconds with a frame over 1.5x the median; frames
over 50 ms a minute 61 vs 32; v1.4 66 % / 45). The three host spares govern how often new upload buffers are made
under heavy copying, so they go back to v1.4's values; the three card-budget settings act only near the card's
budget and are what removed the stutter when other programs share the card (512 -> 0 past budget), so they stay.
The split itself was not measured. RAM cost: `BUFFERS_AHEAD=512` had saved about 0.44 GiB; the other two were never
measured.

**Measured:**
- Check (the test squad, exe 55CE2D56 of the same code), on the boat state: CLEAN. Settings read back (the three
  absent, the others present); world at 40 s; no frame over 1 s in play (longest 119 ms); 0 error lines, no stall,
  no driver error, 0 Streamline tag lines, 0 mutex skips, 0 rescue fires; 39.0 / 77.9 frames rendered / shown a
  second, median 25.1 ms; in the play window 50 % of seconds with a frame over 1.5x the median, 75 frames over 50 ms
  a minute. Not comparable with the heavy-area numbers above (another place); the start from the owner's prison
  state and the launcher start were not run (stopped by the overseer: the owner's profile stopped at its legal
  notices).
- Unit tests: the launcher's 32 / 0 and 2 / 0 (`-p victory`); nothing else changed.

**The ways back.** `E:\vt\victory-stable-v1.7.2-4EC554FB.exe` (stable-v1.7.2) and the older copies; or set the three
again through `play-foxhound.ps1 -More @{ VICTORY_BUFFERS_AHEAD='512'; VICTORY_EXACT_POOL_MB='64';
VICTORY_SEND_SPARE_MB='128' }`.

## stable-v1.7.2 (1 Dec 2026, 09:06)

**What it is.** v1.7.1 (v1.6's game code + the launcher parts) with a rescue for the frame-generation mode of
v1.7.1's notes, and log lines around it. Tag `stable-v1.7.2` = `840877c9` on `overnight-tuning` (`v172-prep`
f067273c merged); owner's exe SHA256 `4EC554FB040D69727776FCD779EA03B989DB827DD2A82BA0DB2742EEC1218E50`. The shader
translation and `Cargo.lock` are unchanged, so the shader cache stays valid. v1.7's three game-code branches stay
out.

**Measured:**
- Release check (the test squad, exe 09AF2E60 of the same code; boat, 5 minutes with a holder program keeping
  1,280 MB of the card, then a restart): PASS. Rendered 33.1 / 37.1 a second (66.2 / 74.1 shown), frame median
  30.6 ms, no frame over 1 s in play; 0 error lines, no stall, no driver error; 0 Streamline tag lines, 0 mutex
  skips; the rescue fired 0 times, 0 false fires; 2 lone seconds with a generated frame lost in the 5 minutes, 0 in
  the restart. The mode did not occur, so the rescue has still not met a real occurrence.
- Unit tests at the release commit: all pass but the old size check on `lower.rs` (1,444 passed; victory-gpu
  664 / 0 / 43, victory-hle 225 / 0 / 3, the launcher's 32 / 0).

**The ways back.** `E:\vt\victory-stable-v1.7.1-1BCFB728.exe` (stable-v1.7.1) and
`E:\vt\victory-stable-v1.6-7305F63B.exe` (stable-v1.6), over `<main checkout>\target\release\victory.exe` for one
session; or `VICTORY_FG_RESCUE=0` (through `play-foxhound.ps1 -More @{...}`) to keep v1.7.2 without the rescue.

**What changed against stable-v1.7.1:**

- **Frame generation's rescue, ON in the launchers** (`VICTORY_FG_RESCUE=1` in scripts\play-foxhound.ps1, which the
  frame-generation launcher starts, and in `victory play`'s settings; the exe's own default stays off;
  **`VICTORY_FG_RESCUE=0` turns it off**). Some starts enter a mode in which Streamline now and then finds no depth
  or motion-vector tag ("Failed to find global tag ...", then "Couldn't lock the mutex on sync present - will skip
  the present") and that present shows no generated frame. When 4 such presents come within 60 s, frame generation
  is switched off for one present and on again (at most once in 30 s). Log lines: "frame generation rescue: presents
  kept showing one frame with a missing tag; switched off for one present and on again (VICTORY_FG_RESCUE)", and,
  if Streamline reports a missing tag again within 10 s, "... it did not end the mode ...". **Status:** it passed a
  forced test (`VICTORY_FG_RESCUE_AT`, off by default) and nine starts without a false fire, but has not yet met a
  real occurrence of the mode.
- **Log lines only, no switch:** the game window gaining or losing the foreground or being minimised or restored
  (with the frame number); a present asked to generate frames without depth or motion vectors tagged by us (warn, at
  most once a second, with the present path); a present with frame generation on that showed no generated frame
  (warn, at most once a second: thread, presents in progress, path). A silent untagged line means our code did not
  skip the tags, not that Streamline matched them to the right frame.

## stable-v1.7.1 (1 Dec 2026, 07:12)

**What it is.** v1.6's game code with the launcher parts of the night. v1.7's game code is **withdrawn from the
stable line**, not deleted (its branches stand): the card stall evidence, the first-upload fix and the sender's next
stage. Why: on v1.7-based builds some starts entered a mode in which Streamline skips one generated frame every few
seconds (pairs of "Failed to find global tag 'kBufferTypeDepth' / 'kBufferTypeMotionVectors'" lines, "couldn't lock
the mutex on sync present"); it starts at a switch-on of frame generation and ends at its next switch-off. Counts
(the test squad re-read all 89 runs since 30 Nov 20:29): v1.7-based builds 4 affected of 15 runs; older builds 1 of
74 (on v1.3's code with the refresh fix, 30 Nov 21:41); after the driver's resets at 03:52, older code 0 of 18. The
cause is open: the stall evidence is not it (an affected start had it off), and a sign in the texture traffic was
tested and withdrawn (`lead17\V17-START.md`, `vram\movie-read-all.txt`).

**Then seen on v1.7.1 itself (1 Dec 07:16):** the installed v1.7.1 (v1.6's game code) entered the same mode in the
test squad's launcher start: 74 tag lines, 27 skips at the mutex, 33 s with a generated frame lost, the first pair
1.1 s after a movie's end. So the mode is **not caused by v1.7's code**; it exists on v1.6's code too (and on v1.3's,
30 Nov 21:41). v1.7's changes may raise its odds (4 of 19 v1.7-based starts against 2 of about 80 older), but that is
confounded. v1.7.1 stays the recommended version, and the withdrawal of v1.7's three game-code branches stands until
the rescue is released: lead17's switch of frame generation off and on once when presents keep showing one frame,
with log lines (planned as v1.7.2).

**What changed against stable-v1.7** (tag `stable-v1.7.1` = `eb97a5d8` on `overnight-tuning`; owner's exe SHA256
`1BCFB728DBA0AE9937B4137EFE581ED32F01D43F78C5AC5110368E7BDE99BB7C`; the shader translation is the same as in every release since v1.3, so the shader cache stays valid):
- The game code (`crates`) is v1.6's again, plus the flaky-test fix, which is test code only.
- Kept from v1.7 and new: the checks before the game loads (RAM, the commit limit, free space, the game's drive, the
  card's memory, GPU scheduling, a cold first start, battery and power saving; the 8 GB profile, its table empty);
  `PLAY_FRAMEGEN.cmd report` and `REPORT.cmd` (a short report of the newest run, with the user's name and paths
  taken out, to paste for whoever helps; also R at the mode question); the version line read from the zip's own
  files; the folder path quoted in the cmd files' not-found message, so a folder with ")" in its name (for example
  under "Program Files (x86)") no longer stops every start (broken since v1.4).
- `VICTORY_SLOTS_TOGETHER=1` (v1.6) stays on in both launchers.

**Measured:**
- Launcher check (the test squad): PASS (exe 36CD5F22, the same code): one start through the launcher with 60 s of play and the movies: world at 67 s, 0 frames over 1 s, no "no progress", heaps-wait or error lines, no crash, no driver error; 0 Streamline tag lines, 0 "couldn't lock the mutex" lines, 0 seconds with a generated frame lost; settings read back (SLOTS_TOGETHER=1, no stall-evidence or sender switches); `REPORT.cmd` and `PLAY_FRAMEGEN.cmd report` printed and wrote the report and read the run right; `PLAY_FRAMEGEN.cmd check` found the game ("checks: nothing wrong"), and without `game_dir.txt` said "Game folder not found" and ended; from a folder named `launch test (x86)` the check, `REPORT.cmd` and the report all ran to their end with empty input.
- Unit tests at the release commit: all pass but the old size check on `lower.rs` (1,424 passed; victory-gpu 647 / 0 / 43, the same as v1.6; the launcher's 32 / 0). The report's test no longer reads the stall evidence's source file, which this line does not have.

**The ways back.** `E:\vt\victory-stable-v1.7-E628FC59.exe` (stable-v1.7) and `E:\vt\victory-stable-v1.6-7305F63B.exe`
(stable-v1.6), over `<main checkout>\target\release\victory.exe` for one session; for longer, `reset --hard` to the tag
and a build.

## stable-v1.7 (1 Dec 2026, 04:57)

**Why this release.** "Solid": evidence for the next card stall, a fix in the first-upload arithmetic, two flaky
tests made steady, the sender's next stage in the build but off, and checks before the game loads in the launchers.

**What changed against stable-v1.6** (tag `stable-v1.7` = `c1591eab` on `overnight-tuning`; owner's exe SHA256
`E628FC59440E5ECCB7A665DB6CC329D8A3980EFEFE5676412ACDF14222AE535D`; shader translation unchanged, so the shader cache stays valid):
- **Card stall evidence, ON** (`VICTORY_STALL_EVIDENCE`, log only): when a fence of ours sees no progress, one dump
  to the log: the pipelines first bound in the last seconds, the last submissions, each fence's signalled and
  completed value, a present in the system, the device's removed reason. No wait, nothing sent; tens of nanoseconds
  per submission. `0` turns it off.
- **First uploads charged once:** the window charged a texture's first upload twice against the room before it;
  fixed arithmetic, no switch (a switch would only bring the error back).
- **Sender's next stage, OFF:** card-step slots written by the sender thread (`VICTORY_OFF_LINE`, with
  `VICTORY_OFF_LINE_CHECK` and `VICTORY_OFF_LINE_THREADS`) and the settle without the lock
  (`VICTORY_SETTLE_UNLOCKED`); all off, not measured in a game yet.
- **Tests:** two victory-gpu tests no longer depend on the others' shared state (the flaky pair of earlier notes).
- **Launcher checks** (both launchers and `PLAY_FRAMEGEN.cmd check`): before the game loads, plain lines with what to
  do about RAM, the commit limit (warned under 60 GB, measured), free space, the game's drive, the card's memory, GPU
  scheduling, a cold first start, battery and power saving; an 8 GB profile for cards with less than 10,000 MB of
  their own memory, its table empty until measured. This PC prints no check line.

**Measured:**
- Release check (the test squad): PASS (boat, 5 minutes with a holder program keeping 1,280 MB of the card, then a restart; exe F3304D37, the same code): rendered 33.4 / 36.9 a second (66.8 / 73.8 shown), preparing 19.0 / 18.3 ms, median 30.1 / 26.6 ms, frames over 50 ms 238 / 104, longest 251 / 184 ms, no frame over 1 s after the world; 0 past-budget warnings, 0 "no progress", heaps-wait or error lines, no stall dump, no crash, no card reset; pictures right; the restart reached gameplay.
- Unit tests at the release commit: all pass but the old size check on `lower.rs` (victory-gpu 667 / 0 / 44).
- A card reset during the tests: victory-shader's hardware test `valu_tests::normalized_buffer_formats_load_correctly_rounded_quotients` failed at 03:52 with "The GPU device instance has been suspended"; the NVIDIA driver logged its error 153 three times at 03:52:46-48, no game running. A re-run of victory-shader, victory-gpu and the app's tests (03:57-04:02) and the full suite on the release code (04:06-04:10) were clean, with no new driver event. The same error came on 28 Nov 13:58, 28 Nov 22:01 and 29 Nov 01:14 (six events), and at neither card stall of 30 Nov: an occasional driver error that recovers by itself; victory-shader's code is unchanged since v1.6. (The narrow re-run counted victory-gpu 666 against 667: one test, `ab::tests::switches_and_seconds_are_read_and_frames_summed_up`, exists only with the `ab` feature, which only the full workspace turns on.)

**Measured tonight and left out** (TRIED.md): `VICTORY_DUE_INDEX` (preparing +0.30 ms on the standing cell),
`VICTORY_BATCH_POOL` (its memory line exists only in diagnostics builds, so the memory it gives back was not
measured; preparing -0.2 ms), `VICTORY_POOL_FULLEST` and `VICTORY_IDLE_RECLAIM` + `VICTORY_SCRATCH_AT_LANDING`
(preparing 18.4 and 18.5 ms against 20.0, inside the spread), `VICTORY_UPLOAD_ONCE` (not run: the owner's settings
already upload once), the read-only count (70 % of fills wholly read-only; the skip it points to is for later).

**The way back.** `E:\vt\victory-stable-v1.6-7305F63B.exe` (stable-v1.6) and the older copies beside it, over
`<main checkout>\target\release\victory.exe` for one session; for longer, `reset --hard stable-v1.6` and a build.

## stable-v1.6 (1 Dec 2026, 03:30)

**A small step.** One launcher setting turned on; no code changed. The items meant to bring 4-5 ms a frame this night
did not prove out and are closed (below, and in TRIED.md).

**What changed against stable-v1.5.1** (tag `stable-v1.6` = `e980590c` on `overnight-tuning`; owner's exe SHA256
`7305F63B19ECDCDECADD7F365E817668F1F2097029EC52882C133A4CFE414A06`):
- `VICTORY_SLOTS_TOGETHER=1` is the default in both launchers (`play-foxhound.ps1` and `play.rs`, with its test).
  `0` turns it off, through `play-foxhound.ps1 -More @{...}`.

**Measured** (lead16 and the test squad; in-run A/B on the heavy test scene, twice):
- The slots' cost per fill 0.254 -> 0.10-0.11 µs (-57 %).
- Planning 0.74-0.81 ms a frame less in heavy frames (about 0.6 ms at 4,300 fills; an estimate of 1.5 ms at twice
  the draws). Pictures right in every run.
- It was switched off on 29 Nov only because its gain was inside the spread of whole-frame fps then, not for a fault.
- Release check (the test squad, exe 7AB50D0D of the same code; boat, 5 minutes then a restart, no holder program):
  PASS on every criterion: 0 "no progress", heaps-wait or error lines, no crash, no frame over 1 s after the world,
  rendered 31.3 / 35.6 a second (62.6 / 71.3 shown), pictures right; the restart reached gameplay.
- The release check counted 411 frames over 50 ms in its 5 minutes against 133 in v1.5's check. Read side by side,
  v1.6's run was 10-25 % dearer per unit in every part, also in those the setting does not touch (list calls 6.29 ->
  7.87 µs each, the load 58 -> 72 s with twice the hard faults): a busier PC at 03:00 (many agents at work, a download
  program open), not the setting; planning, the one part it changes, fell 3.2 -> 2.8 ms. An in-run A/B on the boat
  settled it (03:13, 90 s, 8 phases a side, movies played): frames over 50 ms a second 0.92 off / 0.56 on, over
  100 ms 2 / 3, longest 104 / 132 ms, planning 2.70 / 2.07 ms, preparing 17.9 / 17.3 ms; each side's long frames sat
  in one burst at a camera cut. Lesson kept: counts of long frames from separate runs are not comparable on this PC
  while agents work; use in-run A/B.
- Unit tests at the release commit: all pass but the old size check on `lower.rs`.

**Closed tonight, not in v1.6** (each a measured A/B, no gain): `VICTORY_GUARD_HOT` (preparing +1.7 ms),
`VICTORY_SLOTS_SPREAD` (no gain on top of SLOTS_TOGETHER), `VICTORY_LIST_JOIN` (1,084 places -> 1,082 copies),
`VICTORY_RANGE_MEMO` (second A/B level; the first one's -2.95 ms was the scene's spread), `VICTORY_GUARD_PARTS` (too
few bytes kept out; to the v1.7 list), `VICTORY_LOG_THREAD=1` and `VICTORY_DSTORAGE_PRIORITY=0` (no gain; the load
was not shorter).

**Open item, not a v1.6 change:** a check mode written tonight reported once 14 parts of the title's memory differing
from our copy, with the guards as shipped, in one second of a cutscene. The cause is being looked into: a false alarm
of the new check, or a real blind spot of the guards.

**The way back.** `E:\vt\victory-stable-v1.5-E21D6A5E.exe` (stable-v1.5 and v1.5.1) and the older copies beside it,
over `<main checkout>\target\release\victory.exe` for one session; for longer, `reset --hard stable-v1.5.1` and a
build.

## stable-v1.5 (1 Dec 2026, 01:00)

**Why this release.** In the owner's session of 30 Nov (23:34-23:36) the card's use ran past a budget that other
programs had shrunk: 134 "Exceeded VRAM budget" lines, 16-31 frames rendered a second, a frame of 1.1 s. The cause:
holes in part-used texture blocks were counted as free room, so first uploads were never refused.

**What changed against stable-v1.4** (tag `stable-v1.5` = `eb983ff8` on `overnight-tuning`; owner's exe SHA256
`E21D6A5E54E7E444B7449051B5E11BC7522E576A93288B19D9D575BA60CBF027`). Settings only, in both launchers; no code changed:
- `VICTORY_POOL_SMALL=1` and `VICTORY_POOL_SMALL_APART=1`: small textures from a pool of their own.
- `VICTORY_FIRST_UPLOAD_UNDER_BUDGET_MB=512`: a first upload only while 512 MB of the budget stay free.
- `VICTORY_BUFFERS_AHEAD=512`, `VICTORY_EXACT_POOL_MB=64`, `VICTORY_SEND_SPARE_MB=128`: smaller host spares.
Each `0` (or empty) turns one off, through `play-foxhound.ps1 -More @{...}`.

**Measured** (lead15 and the test squad; heavy test scene = the opening's night cinematic, boat = a cutscene on the
owner's save with his settings; neither is free play):
- Under a holder program keeping 1,280 MB of the card, one pair on the boat: v1.4's settings 512 warnings, over budget
  30 % of the window, longest frame 1,262 ms, 52.8 frames shown a second; v1.5's 0 warnings, 0 %, 253 ms, 76.5
  shown, the card's use about 1 GB lower, pictures sharp.
- Release check (5 minutes under the holder, then a restart): 11 warnings one at a time, over budget 1 s, no frame
  over 1 s; the restart reached gameplay cleanly.
- Heavy test scene without pressure, one pair: preparing per 1,000 draws 7.43 vs 7.49 ms (level).
- **The released exe has six settings; the checked candidate had seven.** The dropped one is a host-memory pool cap
  (`VICTORY_UPLOAD_POOL_MB=128`): in the gate pair on the heavy scene the card copies went 1.8 -> 2.7 ms for 11 % more
  bytes, the volume explains 0.2 ms, the smaller pool is the suspect for the rest, and its benefit was never
  measured. Taking it out returns that pool to v1.4's behaviour.
- Unit tests at the release commit: all pass but the old size check on `lower.rs`.

**Unchanged / not tested:** the freezes of 2-3 s at loads are unchanged (the title needs 27-29 GB of the PC's 32); a
new area loading in free play was not in any test. `VICTORY_EARLY_TRIM` was tried (the load stall stayed 2.7 s) and is
not in. Known limit KL1: with the small pool apart, the cap on empty texture blocks counts per pool, not in total.

**The way back.** `E:\vt\victory-stable-v1.4-394A1693.exe` (stable-v1.4) and the older copies beside it, over
`<main checkout>\target\release\victory.exe` for one session; for longer, `reset --hard stable-v1.4` and a build.

### stable-v1.5.1 (1 Dec 2026, launcher only; tag `stable-v1.5.1` = `18a30df4`; the exe is v1.5's, unchanged)
- The launcher (`PLAY_FRAMEGEN.cmd`) looks for the game folder beside its own folder and up to three levels above it
  first, then through the top two folder levels of every drive.
- When it still finds nothing, it asks for the folder and writes `game_dir.txt` itself (`game_dir.example.txt` shows
  the form; `game_dir.txt` is ignored by git).
- Started from inside the zip, it says to extract the whole zip first.
- The folder's path is taken as written (no quotes needed); a bad or unwritable answer no longer ends the start.
- With a valid `game_dir.txt` (as the owner's copy has) nothing changes.

## stable-v1.4 (30 Nov 2026, 23:14)

**What changed against stable-v1.3** (tag `stable-v1.4` = `c76e168c` on `overnight-tuning`; owner's exe SHA256
`394A16935646474D05F3889759647B1504D182CADDACB32062D3551AC4E2004E`):
- **Textures hashed at most once a frame** (`VICTORY_HASH_ONCE`, **on**; `0` turns it off): a guarded texture is hashed
  at most once a frame while nothing tells of a write to it. The trade: one write nobody tells of, to a texture that is
  not hot, is found up to 8 frames later, once per texture. It works with hot textures on (the default).
- **Slow memory calls named** (on, warnings only): when one of our memory calls holds the title's address space for
  250 ms or more, the log says which, with its size and kind; a watcher thread names a call still stuck.
- In the code, **off**: XMem's own address search (`VICTORY_XMEM_OWN_SEARCH=1`; upstream 0ee9f6cf, a candidate
  against the card stalls' kind, not run yet); the refresh counters (`VICTORY_REFRESH_SPLIT=1`, for measuring);
  `VICTORY_REFRESH_SPLIT_LONG` (tried: no gain).
- `host.rs`'s test modules moved into files (no code change): the repository's size check passes for `host.rs`
  again; `lower.rs`'s move waits for a release that changes the shader translator anyway, since it would change the
  shader cache's key (a first start of about 28 minutes).
- **The owner's shader cache stays warm:** nothing under `crates\victory-shader` changed since v1.3 and no setting
  that is part of the cache's key changed.
- **Correction (1 Dec, measured by lead15 and the test squad, `lead15\RUNS-KEY.md`):** a changed shader key does
  NOT cost the owner a half-hour start. With a copy of the owner's cache under a new key the world came at 60 s
  with the usual 3.2 s load frame, 3,311 shaders were translated as they were needed, the pipeline library stayed
  valid, and play was normal (median 28.3 ms). The 28 minutes were only ever the preload of all recorded pipelines.

**Measured.**
- `VICTORY_HASH_ONCE` (squad vram, 30 Nov evening): the heavy test scene (the opening's night cinematic, not a chase),
  two pairs: texture hashing 3.48 -> 2.01 ms a frame, the refresh flush -0.53 ms, preparing -0.8 ms; the boat
  cutscene with the owner's game settings (a cutscene, not free play), one pair: hashing 6.00 -> 2.65 ms, preparing
  -1.6 ms, frame median -1.1 ms. No stale texture seen in the shots (faces, walls, water, stickers).
- v1.4 against v1.3 (test squad, read by the lead): v1.3's and v1.4's release candidates (793257F3, 17036A00) in pairs. Heavy test scene (the opening's night cinematic, not a chase), two pairs: fps 32.7 -> 33.5, preparing 20.5 -> 19.65 ms, texture hashing 3.31 -> 1.97 ms, frame median 30.9 -> 29.95 ms, card fills +11-22 % (planning +0.2 ms; read as timing: preparing further ahead), 0 frames over 1 s. Boat cutscene with the owner's game settings (a cutscene, not free play), one pair: fps 35.1 -> 36.1, preparing 19.5 -> 17.3 ms, hashing 5.39 -> 2.50 ms, frame median 28.4 -> 27.4 ms; frames over 50 ms 76 -> 100 (one pair, unresolved). Pictures right in every pair (water, boat, faces); nothing stale. The long run on v1.4: 18.5 of 25 minutes (22:52-23:10) on the owner's save state with his settings (a cutscene sequence with scene loads, not free play), stopped at the owner's word: 0 card stalls, 0 sender warnings, 0 error lines, 0 slow memory-call warnings, no crash; 2 frames over 1 s, both at loads (2.26 s entering the world, 2.11 s at a load while the PC paged); lowest available RAM 499 MB while loading, then 3.9-6.3 GB; card memory 10,391 of 10,550 MB at the end. The restart after it was NOT run: the owner's first start is the restart check.
- The owner's exe is a new build of the tag's commit, the same commit as the tested candidate 17036A00 (a new build, so a new hash).
- Unit tests at the release commit: all pass but the old size check, now on `lower.rs` alone (`host.rs` passes it).

**Tried tonight and left out** (numbers in `docs\TRIED.md`): fat link-time optimisation (no gain), the water's tiled
light (about 1 ms for darker water), planning late (no gain), a faster holder search for card fills (no gain), the
refresh's long pieces split (no gain), moving unaligned twins (cannot be made on this card), narrowing the five
whole-heap shaders (not possible: their store offsets come from the heap itself). The extra card fills that come with
preparing ahead are counted now: +1,585 of +1,795 a frame are held up by flights already on the card's queue.

**Known open items** (as v1.3): the graphics debug layer's id 538 errors on the stable code (~29 a frame, no call site
traced); the card stalls of 30 Nov (cause unknown; the 60 s guard ends the run); the size check fails on `lower.rs`;
two unit tests fail now and then when the suite runs in parallel (shared test state).

**The way back.**
- The exe: `E:\vt\victory-stable-v1.3-F29775B6.exe` (stable-v1.3), and the v1.2, v1.1 and 5ea35701 copies beside it:
  copy one over `<main checkout>\target\release\victory.exe` for one session (the game queue puts the main checkout's
  own build back after every call).
- For longer: `git -C <main checkout> reset --hard stable-v1.3` on `overnight-tuning`, then a build.
- One switch: `play-foxhound.ps1 -More @{VICTORY_HASH_ONCE='0'}`.

**Giving the code to someone else:** a copy without the history (`git archive --format=zip -o victory.zip stable-v1.4`).

## stable-v1.3 (30 Nov 2026, 18:56)

**Why this release.** In the owner's own play of v1.2 a chase took fps on screen from about 70 to 40-55. The cause
(read from his session log): not the card's memory but our side that prepares submissions, at twice the draws (7,294 a
frame against 3,896). That one thread took 41.6 ms a frame while the card waited behind it. v1.3 takes work off it.

**What changed against stable-v1.2** (tag `stable-v1.3` = `cee10bdf` on `overnight-tuning`; owner's exe SHA256
`F29775B6582AD37A58E1335104EC6B4A5A3808918D3407B944FE137EAEF7BCF6`):
- **The sender** (`VICTORY_SUBMIT_SPLIT`, **on**; `0` turns it off): the next submission is prepared while
  the last one is sent, on a thread of its own. Ported from upstream and reviewed three times (design, lock order, the
  follow-up). It holds up to four submissions (`VICTORY_SUBMIT_SPLIT_DEPTH`, the code's default 4; depth 1 was not ahead with the striped lock on).
- **The guards' lock in stripes** (`VICTORY_GUARDS_SHARD`, **on**; `0` turns it off): fewer waits for one lock
  inside the refresh of textures and buffers. Its lock order reviewed: ship.
- Tried and left out: the water's tiled light (`VICTORY_WATER_LIGHT=0`, upstream dc76e3f2): about 1 ms (3 %) for
  visibly darker water on our base, which already has the dark-tile fix. The water stays as in v1.2.
- Documents: `docs\TRIED.md` brought up to the evening of 30 Nov (the "turn" rows on the owner's saves corrected to
  "camera cuts in a cutscene").

**Measured** (single runs and pairs, squad vram, 30 Nov evening):
- **Where:** the heavy test scene is the opening's night cinematic (the cell save, ~3,500 draws a frame), **not a chase**.
  The long run is the owner's-save state with his own game settings: **a cutscene sequence with scene loads, not free
  play**. Free play, and the chase itself, are the owner's to test.
- Heavy test scene, frame median (ms; controls 35.9 / 36.1 / 35.1):

| | frame median |
|---|---|
| sender, depth 4 | 33.7 / 35.0 |
| sender, depth 2 | 34.8 (one run) |
| sender, depth 1 | 32.7 (one run) |
| striped lock alone (three pairs, change against control) | -3.0 / -2.1 / +0.1 (refresh -1.3 / -0.6 / -0.9) |
| both together, depth 4 (harness summaries, one control pair around each) | fps median 30.4 vs 29.1 / 29.1; preparing 20.4 vs 23.5 / 23.1 ms; frames > 50 ms 29 vs 40 / 46, 0 > 100 ms |

  With the sender the planner hands the card 4,760-6,030 fills a frame against 3,205 without (planning +1.0 to 1.5
  ms; planning time, not card time). Cause read, not yet counted: a fill goes to the card when the bytes it reads lie in
  the shader-write ranges a flight still in the air declares, and those are wide; planning earlier, as the sender and
  the striped lock both do, meets more such flights. Depth does not change it. A counter comes after v1.3.
- The sender's gate runs (diagnostics build, the graphics debug layer on): switch on, no stall, 0 errors of ours,
  0.00 submissions sent that were not its own in 266 s, no new debug-layer kind, frame generation 2.00, pictures right.
- The long run (squad vram, read by the lead): the soaked exe was the release candidate built from f3108111 (SHA-256 793257F3, the same code as the tag; the tag differs in two comments), on the owner's save with his own game settings: a cutscene sequence with scene loads, NOT free play. 1,471 s measured + 118 s "spin" window (18:22-18:51), then a restart. 0 "host fence: no progress", 0 sender heaps-wait warnings, 0 error lines, no crash, no warning kind the control on that save lacks; frame generation 2.00 shown per rendered in every 5-minute block; card memory flat at about 10.0 GB of a 10.9 GB budget; fps 36.5 mean / 33.2 median rendered (66.0 shown); 214 frames over 50 ms (97 in the first 5 minutes after loading) and 9 over 100 ms; one 4.2 s frame at a scene change while Windows paged (hard faults up, available RAM 3.8 -> 1.8 GB), not the card; available RAM lowest 434 MB for a moment in the first minutes, never under 1 GB for a minute. The restart right after reached gameplay (world 57 s, gameplay 108 s; 41.5 fps rendered, 82.3 shown, 0 errors). NOT comparable with v1.2's long run of the morning (another save state and other game settings): it shows the build is safe over 30 minutes, not that it is faster there.
- Unit tests at the release commit: the full workspace suite passes but the old asset-policy size check of `lower.rs`
  (and, now and then, two flaky tests: see v1.2); the sender's tests 5 / 5, its three card tests ran on the card.

**Known open items.**
- The graphics debug layer reports about 29 errors a frame (id 538) on the stable code itself: a resource in
  COPY_DEST state used as a root shader-resource view (75,674 in one heavy-scene run) or as a copy source (29,042),
  plus 2 heap-limit warnings (id 645). The driver tolerates them; no call site is traced yet.
- The card stalls of 30 Nov (02:09, 14:06): cause unknown; after one only a PC restart helps. The 60 s guard ends the run.
- The repository's file-size check: `lower.rs` is over the line since 5ea35701; `host.rs` 102 bytes under it. They are
  to be split after v1.3.

**The way back.**
- The exe: `E:\vt\victory-stable-v1.2-4B6A3718.exe` (stable-v1.2), `E:\vt\victory-stable-v1.1-2BAC83C5.exe`,
  `E:\vt\victory-stable-5ea35701.exe`: copy one over `<main checkout>\target\release\victory.exe` for one session (the
  game queue puts the main checkout's own build back after every call).
- For longer: `git -C <main checkout> reset --hard stable-v1.2` on `overnight-tuning`, then a build.
- One switch at a time: `play-foxhound.ps1 -More @{VICTORY_SUBMIT_SPLIT='0'}`, `@{VICTORY_GUARDS_SHARD='0'}`,
  each in the F1 menu too, where shown.

**Giving the code to someone else:** a copy without the history (`git archive --format=zip -o victory.zip stable-v1.3`).

## stable-v1.2 (30 Nov 2026, 10:40)

**What changed against stable-v1.1** (tag `stable-v1.2` = 6c7c6007 on `overnight-tuning`; owner's exe SHA256 `4B6A371894D56FC6FA5D1441DCBFE1786A85AEE023D83994400D5F79CE6E6CB3`):
- **Stale alias fix, on** (`VICTORY_ALIAS_REFRESH_CHECKED`; `0` turns it off): within one list, an alias view kept old
  texels when its source was written and copied elsewhere before the alias was read again; the old build had this too.
  Reviewed by the locks squad ("ship"); its tests and the diagnostics type check passed. The alias line in the log now
  also counts the copies the fix adds.
- **The load-time pipeline list is saved every 60 s** (`VICTORY_EARLY_SAVE_S=60` in both launchers): a crash or a forced
  close no longer loses up to ten minutes of it. On the owner's save a one-minute turn made 16 pipelines on first sight
  instead of 62 and waited 66 ms for them instead of 861 (perf squad, call 13).
- A tool script (`tools/perf-night/turn-attr.py`) takes its folder from `--dir` or `VICTORY_BENCH_DIR`; no local path is
  written in the tree any more.

**Measured.**
- Stale-alias fix, in-run A/B on the owner's save (`ram-owner-0016`): it added 0.00 copies a frame in every second,
  its "on" phases included, so the case it guards against did not come up on this save and it cannot change the picture
  there; fps level (gameplay -0.3 %, turning -1.9 %, both far inside the spread between turns); 0 error lines. The
  gameplay window of that run lost focus (91 %), so its long-frame counts do not count. What is not shown: that it
  fixes a picture the owner sees.
- Reference runs on the owner's save, launcher settings, 20 s gameplay + 60 s turning:

| | gameplay fps (on screen) | turning fps (on screen) | turning frames > 50 / > 100 ms, longest |
|---|---|---|---|
| stable-v1.2 | 41.0 (82.1) | 30.4 (60.8) | 88 / 7, 132 ms |
| stable-v1.1 | 41.2 (82.0) | 29.2 (58.4) | 133 / 16, 156 ms |

  A guide, not proof: in both runs the PC's available RAM fell below the 1.5 GB the measuring rule asks for during the
  turn (232 MB and 392 MB). Card memory stayed under its budget in both.
- **The 28-minute soak of stable-v1.1** (the same code as v1.2 apart from the changes above): alive for 1,730 s, 0 error
  lines, private memory flat at 25.8-25.9 GB, the card at most 10,293 MB of ~11,140 and never over, frame generation
  on throughout except two ~3 s scene changes. Its bad frames came only with paging in the game's first three minutes
  (one of 5.2 s) and at a scene load; nothing over 100 ms in the quiet minutes after. A restart straight after it
  started normally.
- Unit tests: the full workspace suite three more times on the release commit: the old asset-policy size check of `crates/victory-shader/src/emit/lower.rs` fails as on every build since 5ea35701; one run also had one victory-gpu test fail (`views_off_their_elements_get_a_copy_of_their_bytes`: a buffer 6 MB wide where 64 KiB was expected, the size of a buffer another test made at a reused address: shared test state). Earlier one full run had `watch::tests::faults_that_take_no_lock_tell_the_same` fail ("it is not guarded"); it passed in the three runs and alone (41 / 41). Both files are the same as on stable-v1: known flaky tests when the suite runs in parallel.

**The way back.**
- The exe: `E:\vt\victory-stable-v1.1-2BAC83C5.exe` (stable-v1.1) and `E:\vt\victory-stable-5ea35701.exe` (the old
  stable) beside the owner's exe; copy one over `<main checkout>\target\release\victory.exe`. The game queue puts the
  main checkout's own build back after every call, so for more than one session move the branch:
  `git -C <main checkout> reset --hard stable-v1.1` on `overnight-tuning`, then a build.
- One fix at a time: `VICTORY_ALIAS_REFRESH_CHECKED=0`, or `VICTORY_EARLY_SAVE_S` set to empty, through
  `play-foxhound.ps1 -More @{...}`.

**Giving the code to someone else:** make a copy without the history, for example
`git archive --format=zip -o victory.zip stable-v1.2`. The history still holds an old local path in one file and every
commit's author e-mail; the tree itself holds neither.

## Status (30 Nov 2026, 06:00)
- **The first stable version is out:** `overnight-tuning` in the main checkout fast-forwarded 5ea35701 -> **ac760633**,
  local tag **`stable-v1`** (never pushed). The owner's exe is its build: `E:\vt\VIctory-NVIDIA\release\victory.exe`,
  installed to the main checkout's `target\release\victory.exe` (where the launchers look), 12,953,088 bytes,
  05:57, SHA256 `C20A31AE1752BB937BFC0CBB80EC66BE416704CDF5291E09D9FA379CD8FD546F`.
- The way back: the old exe beside it, `E:\vt\victory-stable-5ea35701.exe`, SHA256
  `CFB8B8FC734B44AA9041C9823F65DC8EFAC3F107D91F9278F92A707A86B33212` (see "How to go back").
- Built from local branch `candidate` (= stable-v1) in an integration worktree. Nothing pushed. Work log of the night: `notes\integration\CANDIDATE-worklog.md`; conflict reviews
  `notes\integration\REV-*.md`; rebuild script `harness\integration\remerge.ps1`.

## What is in (121 commits on top of 5ea35701, by squad)
| squad | branch @ tip | what |
|---|---|---|
| locks | t3/host-fence-stall-timeout @ 01d343e6, night-hardening @ 43b4d635 (25 more) | a card stall ends the run with a reason after 60 s instead of freezing; relay panic guard; seven fixes from the lock audit (presenter self-relock, held descriptor views, thin lists hold their pipelines, exit and close deadlines, fence events set by list writes, XMem remaps validated, the other fence waits bounded) |
| ports | night-ports @ bd1a1fec (26) | upstream ports, each behind a switch |
| perf | t3/camera-turn-heavy-scene-perf @ b82f47c3 (17) | measurement switches, pipeline warm-up work, EARLY_SAVE_S, PIPELINE_WAIT_ONCE, CARD_SPARES (all off) |
| ram | night-ram @ 0df63964 (33) | the small-texture pool and memory switches (all off; the last 8 commits never ran with their switches on) |
| card | t3/gpu-time-autopsy @ aac61233 (2), t3/card-compare-fix @ 0f9db0a0 (4) | card-time measurement (off); two fixes of the card compare (a stale card hash) |
| integration | 12 commits | 5 merge fixes (C2, C3, C5, C10, a comment), launchers in step, `-PictureFixes`, the ON list |
(`t3/pipeline-first-sight-stall-fix` is in through camera-turn, which holds the same commit.)

## What is on
- **Switched on in both launchers (commit e4dc7902):** `VICTORY_ALIAS_DIRECT=1` (alias copies in one copy, upstream
  1ef976c3), `VICTORY_WINDOWS_BAR_MB=1024` (windows the CPU fills in card memory it maps; card squad: about +1.4 fps
  standing) — at the tag only; 0 again since `0bc61f0d` (see the box at the top).
- **On by default in the code** (off switch in brackets): bounded fence waits (`VICTORY_FENCE_STALL_S=0` waits for
  ever), relay panic guard (`VICTORY_RELAY_PANIC_FATAL`), held views (`VICTORY_VIEW_HELD=0`), thin lists hold
  pipelines (`VICTORY_THIN_HOLD_PIPELINES`), exit/close deadlines (`VICTORY_EXIT_DEADLINE_S=120`,
  `VICTORY_CLOSE_SAVE_S=120`), presenter fix, fence events, XMem validation (no switch), card compare fixes
  (`VICTORY_COMPARE_FULL_REHASH=0`, `VICTORY_COMPARE_SAME_REHASH=0`).
- **Behaviour the owner may notice:** a card stall ends the game with a reason after 60 s (it froze for ever); a
  failed `Signal` in a synchronous submission ends the run (it was a warning); the opt-in keep-awake worker ends the
  run on device removal; closing the window and the title's exit are bounded at 120 s.
- **Off** (can be switched on later as settings): QUIET_WAITS, CHECK_RUNS, FILL_TITLE, INDIRECT_KEEP, ANISO,
  EARLY_SAVE_S, PIPELINE_WAIT_ONCE, CARD_SPARES (`notes\perf-verdict.txt`: not clearly better / untested where it matters /
  nothing reused), everything of the ram squad, card-time measurement.
- **Picture fixes, opt-in:** `play-foxhound.ps1 -PictureFixes` sets `VICTORY_BVH_MISS=1` (no purple/magenta plants
  from unbuilt ray structures) and `VICTORY_NAN_SCRUB=1` (no black blobs). Off by default: both are shader-cache keys
  (the first start re-translates every shader) and their cost is not measured yet. The Rust launcher `victory play`
  sets them. The owner has played without them all along.

## What was measured (05:27-05:55, other squads standing still)
Candidate ac760633 (= stable-v1) with the ON list, against the old stable exe, both on the owner's save
`ram-owner-0016` (boat, daylight), mode 3 (DLSS + frame generation 2x), 20 s gameplay + ~8 min spin, back to back:
| | fps gameplay | fps spin (shown) | spin > 50 ms / > 100 ms, longest | settled 7 min* > 50 / > 100, longest | private (settled) | working set | available RAM (settled min) | card / budget |
|---|---|---|---|---|---|---|---|---|
| stable-v1 | 44.7 | 33.8 (67.7) | 89 / 4, 503 ms | 4 / 0, 58 ms | 25.0 GB | 19.9-20.7 GB | 1,884 MB | 10,482 / 10,991 MB |
| old stable | 41.5 | 32.4 (64.7) | 67 / 1, 154 ms | 4 / 0, 61 ms | 25.4 GB | 19.2-20.0 GB | 3,114 MB | 10,156 / 10,846 MB |
\* after the game's first 3 minutes (the memory rule's window), from the log's per-second frame lines.
- +4 % fps in the spin, +8 % in gameplay. Same long frames once settled.
- **Seen, not explained:** stable-v1 had three frames of about 500 ms 20-25 s into its spin (05:36:46-51), while the
  PC's available RAM was at its low of 456 MB; the old stable's dip at the same point (449 MB) gave one 154 ms frame.
  Inside the first 3 minutes of the game; nothing like it in the 7 minutes after.
- 0 ERROR lines in both; the same 20 WARN kinds; screenshots at the same moments look alike (gameplay close-up,
  boat on the bay: `runs-integration\shot-integration-cand8-*.png` / `shot-integration-stable8-*.png`).
- Card uses ~330 MB more (windows in card memory, as intended); no over-budget seconds, no Streamline budget lines.
- Short runs to gameplay: integration-smoke1 (90a169b3, every new switch off) 33.7 fps, integration-fsmoke
  (ac760633, ON list) 36.5 fps, both reached gameplay, 0 ERROR lines.
- Unit tests (`cargo test --release --locked --workspace --lib --bins`, twice): all pass but one, `xtask`
  `repository_passes_policy`: `crates/victory-shader/src/emit/lower.rs` is 667,523 bytes, over the 655,360-byte limit.
  It fails the same on the old stable 5ea35701 (same file, same size); nobody touched it tonight.
- Not seen in any run: card's "whole pieces fetched after a submission the same as the CPU's side, queued to be
  hashed anew" line (the case did not occur).

## Merge conflicts and resolutions (all reviewed by someone who did not make them)
C1 pool.rs doc (ports x ram) · C2 texture.rs direct alias copy missed card's marker (ports x card; silent) ·
C3 resource.rs slot-evict age vs soft budget (ports x ram; silent) · C4 quiet waits x card markers ·
C5 two `spare_blocks` and a lost `DEPTH` (ports x ram; type errors git did not see) · C6 one perf commit in two
branches · C7 hardening x ports (held views, GONE_NEUTRAL, NULL_CBV) · C8 perf x ports (`Shader` field) ·
C9 hardening x ram (held refs through try-only slot eviction) · C10 hardening x ram type error · C11/C12 card x card
(rehash passes inside the timed span). Details: `notes\integration\CANDIDATE-worklog.md`, reviews `notes\integration\REV-*.md`.

## Known limits
- KL1: with ram's small pool apart (`VICTORY_POOL_SMALL_APART=1`, off), `VICTORY_SPARE_BLOCKS=n` caps each texture
  pool, not both together (up to 1 GiB of empty blocks). Do not switch it on without a shared count.
- KL2: ram's `VICTORY_FIRST_UPLOAD_SIZED=1` (off) is unsafe together with `VICTORY_VIEW_HELD=0`. Never both.
- The `xtask` asset-policy test fails on lower.rs's size (old, see above).
- The ram squad's last 8 commits and card's second compare fix ran only with their switches off / their case not hit.

## How to go back
- **The exe:** copy `E:\vt\victory-stable-5ea35701.exe` over
  `<main checkout>\target\release\victory.exe` (the launchers start that
  file). But the game queue puts the main checkout's own build back after every call, so for more than one session:
- **The branch:** `git -C <main checkout> reset --hard 5ea35701` on
  `overnight-tuning` (the old commit; `stable-v1` stays as a tag), then a build (the queue's `-Runs none` call from
  the main checkout). The launcher settings go back with it (play-foxhound.ps1 at 5ea35701).
- **A single switch:** each on-by-default fix has its off switch above; `-More @{VICTORY_ALIAS_DIRECT='0'}` or
  `@{VICTORY_WINDOWS_BAR_MB='0'}` on play-foxhound.ps1 turns off the two settings.

## The three ~500 ms frames in stable-v1's 8-minute run (for squad `perf`)
Run `integration-cand8` (stable-v1 = ac760633, ON list, save ram-owner-0016). Game log
`runs-integration\bench-integration-cand8.log`, memory per second `runs-integration\mem-integration-cand8.csv`, marks
`runs-integration\bench-integration-cand8.marks.json` (spin from 05:36:25). Control: `integration-stable8` (old exe, same save,
spin from 05:46:48), `runs-integration\bench-integration-stable8.log`, `runs-integration\mem-integration-stable8.csv`.
- Frames: 05:36:46 longest 503.3 ms, 05:36:47 497.1 ms, 05:36:51 466.4 ms (the log's once-a-second
  `frame_times` lines); also 05:36:42 101.6 ms. Nothing over 100 ms after 05:36:51 (7.5 min).
- Hard faults per second (mem csv): 05:36:46 +256, :47 +316, :48 +103, :49 +124, :50 +262, :51 +71, :52 +225, :53 +150
  (0-7 a second before). Available RAM 1,541 -> 1,275 -> 892 -> 739 -> 456 -> 456 -> 868 -> 526 MB; working set
  22.5 -> 23.5 GB; private 26.7-27.2 GB.
- The old exe at the same point of its spin (05:47:00-15): available RAM as low (449 MB min), working set 22.5-23.6 GB,
  but hard faults 0-7 a second, longest frame 154 ms (05:47:01).
- Same pipeline work in both windows (spin's first 35 s): shaders translated 64 vs 66, host pipelines made 55 vs 52,
  first binds 905 vs 950. 05:36:46 had 65 first binds in that second.
- Differences in the log: "a texture picked by index changed after its upload with nothing to tell of it: uploaded
  again" 42 times vs 2; first host textures admitted just over the room line ("black face fix") in thousands in
  05:36:47-52 (so_far counter 6,500-10,000 a second).
- Reading: the long frames are the game waiting on pages read back from disk (hard faults) while the PC was out of
  free RAM; the old exe at the same RAM low did not fault. Open: why stable-v1 faults there (the 1 GB of windows in
  mapped card memory, `VICTORY_WINDOWS_BAR_MB=1024`, is the newest thing in that path; the texture re-uploads above
  are the other candidate). A/B worth running: stable-v1 with `VICTORY_WINDOWS_BAR_MB=0` on the same save.
- Followed up (perf call 8, 30 Nov ~08:45): the dip did not reproduce, with the windows on or off. The long frames go
  with paging when the PC is out of free RAM, as in the 28-minute soak of stable-v1.1 (section stable-v1.2).

## The next round: how a squad branch gets onto stable-v1
- New work starts from the tag: `git worktree add <path> -b <branch> stable-v1` (or `git switch -c <branch>
  stable-v1`). Every behaviour change behind a default-off switch whose off path is exactly stable-v1's.
- A branch from tonight that is NOT in stable-v1 (or got commits after its tip above) is rebased onto it:
  `git rebase --onto stable-v1 <its old tip that is in stable-v1> <branch>`; for night-hardening, night-ports,
  night-ram, camera-turn, gpu-time-autopsy and card-compare-fix the "old tip" is the tip in the table above.
- Integration: `remerge.ps1 -Base stable-v1` with the new branches in its `$inputs` list (edit the list; the old
  inputs are ancestors of stable-v1 and are skipped as "already in"). `on-top.txt` must be emptied first (its
  commits are in stable-v1). rerere keeps tonight's resolutions. After every remerge: checkq (two of tonight's
  defects were type errors in merges git called clean), then one reviewer per resolution.
- A release: fast-forward `overnight-tuning` to the new candidate, tag `stable-vN`, build the main checkout through
  the queue, keep the previous exe beside it under its tag's name.

## Plan (2 Dec 2026): frame drops in intense scenes (the chase, gunfire)

Written by a read-only analysis agent from the owner's session of 2 Dec 08:00-08:16. Nothing of it is built yet: the owner asked for the plan only.

### Frame drops in intense play (chase, gunfire): the plan (agent `plan`, 2 Dec 2026)

Material: the owner's free roam with wanted stars, `%LOCALAPPDATA%\victory\logs\victory-nvidia-20261202-075900.log`
(v1.9.7 settings: Series S, output 1440, DLSS performance, FG 2x, THIN_THREADS 12), checked against his 07:29 session
(same signature, numbers within 1-2 ms). Scripts and tables: `S\v198\plan\` (`persec.py` builds one row per second,
`summ.py` per minute, `fit.py` costs against draws, `hitches.py` seconds with a frame over 100 ms). M = measured in
the log, C = read in code, E = inference. "Draws" = the title's indirect executions per frame (the 5-second line's
draws/frame agrees: ~3,400 quiet, 6,100-9,100 hectic).

#### 1. What the log shows

**Focus first (M).** Of the ~920 seconds of play after the world came, 401 had the game in front (FG 2.00 shown per
present) and 522 did not (08:07:50-08:09:01 and 08:09:06-08:16:03: "T3 Code" in front; FG at 1x, shown = rendered,
33-39 a second). Part of the owner's "about 40 shown" in this session is focus, not load. The rest of this section
uses in-front seconds only, grouped by draws per frame (n = seconds):

| in front, by draws per frame | <3,000 (n 108) | 3-4k (79) | 4-5.5k (84) | 5.5-7k (57) | >7,000 (47) |
|---|---|---|---|---|---|
| frame (ms) / rendered / shown a second | 25.1 / 40 / 80 | 30.7 / 33 / 65 | 31.6 / 32 / 63 | 42.7 / 23 / 47 | 45.5 / 22 / 44 |
| card: our work queued, ms a frame (busy %) | 21.6 (86) | 25.6 (83) | 27.3 (86) | 34.3 (80) | 35.6 (78) |
| card idle behind our submitting thread, ms | 3.2 | 4.3 | 3.7 | 7.0 | 8.4 |
| thread that prepares submissions, ms a frame | 24.2 | 28.4 | 30.0 | 37.0 | 37.8 |
| submitting thread waiting for the card, ms (of it page remaps) | 2.2 (1.2) | 3.3 (2.4) | 3.5 (2.4) | 7.4 (5.7) | 7.1 (5.4) |
| list translation, thread-seconds a second (12 workers) | 5.8 | 6.3 | 6.6 | 7.5 | 7.5 |
| card fills a frame / hash+compare passes / host lists | 900 / 530 / 210 | 1,700 / 550 / 211 | 2,350 / 560 / 211 | 3,700 / 580 / 213 | 4,200 / 580 / 214 |

- **The hectic minutes are a slow plateau, not a string of hitches (M).** 08:05:07-08:07:18 (chase/gunfire, in front):
  rendered 20-25, shown 40-50, median frame 40-50 ms; frames over 50 ms 246-390 a minute, over 100 ms only 3-15 a
  minute. The quiet minute 08:02: rendered 37, shown 74, over 50 ms 13 a minute, over 100 ms 0.
- **Everything scales with draws (M, r = 0.78-0.93, both sessions):** frame time +3.9 ms per 1,000 draws; the card's
  queued time +2.8 ms per 1,000 (base 15 ms); the preparing thread +2.7 ms per 1,000 (base 18); refresh +1.1;
  descriptor records +0.6; page-remap waits +0.9; the relay's landing +2.2. The cost per list call stays flat
  (5-7 us): no sign of a new slow path, only more work (same finding as the 30 Nov chase in TRIED.md, now on v1.9.7).
- **Hitches (single long frames), M:** ~30 seconds in 15 minutes held a frame over 100 ms. Most are 100-170 ms in
  hectic seconds, each with the remap wait up (5-8 ms a frame) and Streamline's "frame rate over 100 ms, resetting
  frame timer" (a pacing reset the owner can see). The worst in play: 1,050 ms at 08:05:02, when play resumed after a
  pause menu: the submitting thread waited 182 ms a frame in page-remap settles while the relay took 198 ms a frame
  to land, descriptor records 175 ms a frame. Others: 1,849 ms at world entry, 568 and 758 ms at menu changes,
  283 ms at 08:07:17.
- **Pipelines are not it here (M):** ~45 pipelines made during play after the load, 18 draws dropped while being
  made; only 2 of the ~30 hitch seconds had a pipeline made in them. The 1,100-2,300 draws a frame "dropped without a
  host pipeline (0 being made)" in hectic seconds are draws the title cannot have here, not a wait.
- **Memory (M):** card budget 9.8-10.1 GB, the texture queue "no room" in 1-4 of 12 looks a minute in hectic minutes
  (textures wait; TRIED: a full card costs no frame time). New-memory waits (MakeResident) 3.3-10 s a minute, all
  threads, on the list workers (TRIED, `uav_buffer`); no slow memory-call line, no paging line in this log.
- **Contradiction with the known facts (M):** the scripted scenes are card-full (90-93 %); hectic free play is not
  (78-80 %, with 7-8 ms a frame idle behind us). And the remap wait is 5-6 ms a frame on average in hectic seconds
  (8-26 ms in the worst seconds, 182 ms in the resume freeze), not the 3.4-3.7 ms measured on the bench.

#### 2. Causes, ranked

1. **The card is simply full of more work (high confidence, M+E).** At 7,000+ draws our queued card time is 35.6 ms:
   even with no CPU limit the frame cannot go below ~36 ms (28 rendered, 56 shown). 2.8 us of card per extra draw;
   how much of it is the title's own work and how much ours (fills, list boundaries, compare passes, alias copies,
   FG/DLSS) is NOT measured in play. This is what keeps hectic below 30 rendered even after cause 2 is fixed.
2. **The card idles behind our submitting thread, 8 ms a frame (high confidence, M).** Hectic frame 45.5 ms =
   card 35.6 + idle behind us 8.4 + ~1.5. The submitting thread waits for the card 7 ms a frame, 5.4 of it in page-remap
   settles (the title's CopyPageMappings waiting until every flight has landed, C: `host\remap_wait.rs`), then the card
   starves while it catches up. Worth ~5 ms a frame (45 -> ~40 ms, 22 -> 25 rendered, 44 -> 50 shown), E.
3. **Hitches in hectic seconds and at resume: remap settles behind a slow landing (medium, M+E).** The 100-170 ms
   frames and the 1.05 s resume freeze coincide with remap settles of 8-182 ms a frame. Why the relay's landing took
   ~1.2 s at resume is not in the log (page faults after the pause are a guess, E).
4. **CPU oversubscription (low-medium, E only).** List translation alone holds 7.5 thread-seconds a second in hectic
   seconds, on top of the title's ~10 of 16 logical processors standing still, the relay (6 landing threads),
   streaming and pipeline workers. The flat per-call cost argues against heavy contention; no CPU line in the log.
5. Not causes in this session (M): pipeline compiles, card memory, texture uploads (detiling 2-9 MB a frame).

#### 3. Work items, in order

| # | What to build or measure | Expected gain | Risk | Verified without the owner / where his eye is needed |
|---|---|---|---|---|
| 1 | Launchers: `VICTORY_REMAP_WAIT_TOUCHING=count` (exists: the same waits, counters of what `1` would do, C) | none; says per second how much of the 5-8 ms `1` would remove in a real chase | its counters' own cost, small | harness: in-run A/B `count` vs `0` on the boat cutscene (no fps change expected). Then from his ordinary play (log-only) |
| 2 | One log line per frame over 50 ms (new, one switch, rate-capped): draws, preparing-thread split (remap settle, card wait, refresh, descriptors), relay landing ms, card queued ms, present ms, pipelines waited, MakeResident ms, focus; plus a per-second line of process CPU and system idle (GetSystemTimes) and the list workers' CPU against wall time | none; attributes every hitch of his play and tests cause 4 | log volume; must stay off the hot path | harness: smoke on the boat cutscene (lines appear, frame median unchanged). Then from his ordinary play |
| 3 | `VICTORY_CARD_TIMES=1` (exists, release build, C): the card's time split by kind, title vs ours | none; sizes cause 1 and decides item 5 | stamps cost card time: measure first | harness: in-run A/B of its own cost on the heavy test scene (~3,500 draws); then one heavy-scene run with it on. In play only as a log option once its cost is known |
| 4 | `VICTORY_REMAP_WAIT_TOUCHING=1` retested where the card is NOT full. New reason: hectic play is 78-80 % card, not 90-93 % (TRIED's bench verdict cannot see a thread-side gain) | hectic 45 -> ~40 ms (~25 rendered, ~50 shown); shorter 100-170 ms frames and resume freeze | medium: a landing runs beside the remap; a missed toucher gives stale bytes. Picture check mandatory | harness: make a scripted scene thread-bound (heavy test scene or boat cuts at the lowest output/DLSS setting so the card drops under ~80 %), in-run A/B (the switch is read at each remap, `VICTORY_AB` supported, C); pause-menu resume as a scripted state if the harness can reach a menu. Then an F1 option, OFF by default: his eye in a chase |
| 5 | Card work of ours per frame, only after item 3 shows our share: fewer, larger host lists (210 a frame, ~28 us each, ceiling 3-5 ms), joining execute calls (0.3-0.55), merged compare passes (~580 passes, 0.9-1.0), alias views by format casting (0.25-0.41). All sized in TRIED section 9, never built | 2-6 ms of card a frame, in quiet and hectic alike: needed to reach 30 rendered at 7,000 draws | medium-high (structural; states and barriers) | harness: heavy test scene with card times, in-run A/B, picture check. His eye only for the final release |
| 6 | Price one card fill: `bare_command_cost` gets a fill case (offline test, no game); fills rise 900 -> 4,200 a frame with draws | if ~1 us each, 3-4 ms of card in hectic; then the existing `VICTORY_FILLS_WHY` counter (branch sender-fills 10a8a4f5) in play | none (test only) | harness/offline |
| 7 | Preparing thread per draw (2.7 ms per 1,000): `VICTORY_REFRESH_EPOCHS` (sized 1-2 ms, not built), planning at hand-over (0.5-2.5 ms, parked) | only once items 4-5 make the thread the limit again | medium | harness: heavy test scene, in-run A/B |

Honest ceiling (E): items 4 + 5 together bring a 7,000-9,000-draw second to ~30-36 ms, i.e. about 28-33 rendered
(56-66 shown). A steady 30 / 60 in the worst chase is not in hand with any measured lever; with SMOOTH 60 on (v1.9.6)
the quiet places would sit at 60 and the hectic ones at 50-60 instead of 40-50.

For the owner, now, no build: keep the game window in front while playing (57 % of this session's play seconds ran
at 1x because another window was in front); this alone separates "40 shown" from "40-50 shown in a chase".

#### 4. Do not retry (TRIED.md, with numbers there)
- `VICTORY_PRESENT_THREAD`: the present stretches on its own thread, more long frames.
- A second preparing thread: 0.10 ms recoverable. A core of its own: nothing on a one-die 9800X3D.
- Upstream `SUBMIT_SPLIT` + `OFF_LINE` form: unsafe on our base (our own sender is on since v1.3).
- `VICTORY_SUBMIT_FRAMES=2`: worse. `VICTORY_UPLOAD_QUEUE=1`: worse. `VICTORY_LEVELS_ON_DEMAND=1`: worse.
- `VICTORY_FILL_TITLE=1`: worse (fills on the CPU).
- `VICTORY_WINDOWS_BAR_MB=1024`: card past budget, FG shows nothing.
- `VICTORY_WAIT_RESIDENT=textures` and `VICTORY_CARD_SPARES`: dropped (more play long frames / nothing reused).
- `VICTORY_HELPER_PRIORITY`, `VICTORY_FAST_CORES=3`, `VICTORY_PASSES_HOT`+`HELPER_PRIORITY=1`: neutral.
- `VICTORY_DSTORAGE_WORKERS=6`, `VICTORY_DSTORAGE_PRIORITY=0` alone: no gain.
- Card budget caps, texture bias and the title's settings file: a full card costs nothing measurable.
- `VICTORY_LOG_THREAD`, `ASK_FIRST`, `SHADOW_HOT`/`CARD_FILL_LOOKUP`/`ASK_ONCE_FAST`/`TEXTURE_NO_JOURNAL`: no gain.
- Fat LTO: no gain. PGO: closed. Water light off: ~1 ms for darker water.
- Refresh long pieces split, faster fill-holder search, planning late: no gain.
- Skipping empty indirect records, joining single-record indirect draws, predication, narrowing global drains,
  narrowing the whole-heap shaders, a second host queue for compute: dead on reading or measurement.
- DLSS performance against quality is already taken (the owner runs performance); ~20 of 26 ms do not scale with
  resolution, so dynamic resolution in hectic seconds is not a lever either (E from the same row).
- "Remap settled behind the work" (title threads' remap waits in cut windows, at most 6.4 % of long-frame excess):
  stays dropped; item 4 is a different path (the submitting thread's settles in thread-bound play).
