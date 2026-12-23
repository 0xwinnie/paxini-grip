# Blind Challenge · Game Mode

Use the project environment with the game extra installed and a connected GEN4 glove.
Keep the fingertips clear while the board calibrates.

```sh
paxini-grip challenge --game --model models/paper_bag_tacnet.npz --calibrate --audio
```

1. Select **Start round** in the Rerun window. Wait for the first touch prompt.
2. Squeeze the center, then the edge. Release fully after each touch. Slide lightly across the surface (0.5–1.5 N) and lift. Follow extra prompts if needed (up to five touches).
3. If pressure persists in free air, lift every finger and select **Zero**. Stay still for one second. This adjusts the session baseline and cancels the current contact. Accepted touches remain. Retry if the glove moved.
4. Select **Correct** or **Incorrect → true class → Confirm label**. Skip an invalid trial. Select **Next round** to start again.
5. **Pause** drops a partial contact. **Resume** waits for release. **Dev Mode** opens the original diagnostic views and automatic exploration. **Game Mode** returns to standby. Switching ends the unfinished round.
6. **Stop & Save** ends the session. Scores and labels are saved locally in `data/sessions/game_*.json`. Skipped and incomplete rounds do not count. The game score excludes Dev Mode trials.

Both views in this launch use touch only and frozen evaluation. Feedback updates the game score without changing model weights. The standard challenge command without `--game` remains available.
