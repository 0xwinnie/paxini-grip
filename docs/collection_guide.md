# Gen 4 collection guide

Install the game and vision extras for the interactive Rerun controls. Launch
`paxini-grip collect-explore` with your label, unique sample ID, operator, `--camera 0 --calibrate --audio`. The default is five rounds of four actions.

1. With a bread label and camera, keep fingertips clear and place the loaf in view. Select **Scan bread** at the top right of the 3D Guide to send a camera snapshot to Gemini using the configured key. The scan determines the bread family and actions independently of the launch label. Bread with at least 75% confidence and a usable outline gets a 3D guide. Unlisted varieties use the general bread protocol. Collection starts automatically when all fingers are clear. Wait for **Collecting** before the first touch. **Rescan** clears the guide and pauses capture until the next successful scan and release. Saved touches remain. A different family after a save starts a new sample ID and counter.
2. Keep the sample facing the same way. Follow the numbered gold area and the action text. Use the nearest corresponding crust, corner or other feature for each action. Gold marks the current round. Green marks completed rounds. The illustration suggests locations and cannot verify physical contact positions.
3. Release fully between actions. If a finger still reads force in free air, select **Zero / hands off** and hold still for one second. This cancels an unfinished touch. Earlier saves remain. If the reading is unstable or too high, check the glove and retry with all fingers clear.
4. Wait for **Collection complete** and the final count. Select **Next Sample** at the top right to assign a new ID and reset the counter. Place the next bread in view and click **Scan bread**. All samples stay in the same dataset with separate IDs. Close the Rerun window to finish. Files stay local.

Without a camera, the guide omits the bread view. Older viewer installations without the interactive dependencies use the standard checklist.
