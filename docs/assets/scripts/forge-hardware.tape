# VHS tape script: ForgeML hardware detection
# Records `forge hardware` showing GPU/CPU/RAM detection output
# Usage: vhs docs/assets/scripts/forge-hardware.tape
#
# Prerequisites: ForgeML installed (`pip install -e ".[all]"`)

Output docs/assets/images/forge-hardware.gif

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

# Scene 1: Run hardware detection
Sleep 500ms
Type "forge hardware"
Sleep 500ms
Enter

# Scene 2: Wait for output showing GPU, CPU, RAM, CUDA info
# The output includes: GPU model, VRAM, CUDA version, CPU model,
# core count, RAM total/available, and training recommendations
Sleep 5s
