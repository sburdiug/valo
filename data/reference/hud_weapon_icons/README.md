# HUD equipment silhouettes

Twenty-one weapon killfeed icons and three armor icons from
[valorant.gs](https://valorant.gs/), build 13.08.00.5627607. Original public assets
were decoded losslessly to PNG; manifest.json stores source URLs and local hashes.
Game assets belong to Riot Games. The unofficial extractor permits reuse with
attribution/link back. Source metadata stays outside the compact price catalogs.

The original weapon barrel points left. The calibrated left HUD field is flipped
before matching; right HUD fields retain their orientation. OpenCV compares tight
white/alpha silhouettes normalized to 96x32, retaining aspect-ratio penalties and
a runner-up margin. Uncertain fields abstain. No agent portraits or image models
are added. Armor type is read only in pre-round, except unambiguous live shield
above 25. See hud_equipment.py and the economy calibration fixtures.

Three tiny broadcast silhouettes in `calibrated_live/` supplement Classic,
Ghost and Bandit at the live HUD's small rendered size. High-resolution API
silhouettes lose distinguishing detail after normalization: Classic then
competes with Bandit, and thin Ghost barrels often miss the acceptance floor.
The additional references retain the same score/margin thresholds and shared
reader for cards and killfeed. Original API icons still serve larger/pre-round
fields and every other weapon. Their source-frame metadata and hashes are in
`manifest.json`; reviewed checks are in `test/fixtures/hud_pistol_checks`.
