# VHS tape script: ForgeML training summary
# Records `forge train llm` showing Rich-formatted training summary table
# Usage: vhs docs/assets/scripts/forge-train-summary.tape
#
# Prerequisites: ForgeML installed (`pip install -e ".[all]"`), config file ready

Output docs/assets/images/forge-train-summary.gif

Require forge

# Terminal settings
Set Shell "bash"
Set FontSize 14
Set FontFamily "JetBrains Mono"
Set Width 1200
Set Height 800
Set Theme "Catppuccin Mocha"
Set Padding 20
Set TypingSpeed 60ms
Set PlaybackSpeed 1.0

# Scene 1: Run training with a config
Sleep 500ms
Type "forge train llm --config forge.yaml"
Sleep 500ms
Enter

# Scene 2: Wait for Rich training summary table to render
# The summary table shows: model name, dataset, task type, device,
# LoRA config, training hyperparameters, output directory
Sleep 5s

# Scene 3: Decline the "Start training?" prompt
Type "n"
Enter
Sleep 1s
