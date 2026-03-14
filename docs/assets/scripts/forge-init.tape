# VHS tape script: ForgeML interactive init wizard
# Records `forge init` showing template selection across 5 modalities
# Usage: vhs docs/assets/scripts/forge-init.tape
#
# Prerequisites: ForgeML installed (`pip install -e ".[all]"`)

Output docs/assets/images/forge-init.gif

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

# Scene 1: Start the init wizard
Sleep 500ms
Type "forge init my-chatbot"
Sleep 500ms
Enter
Sleep 3s

# Scene 2: Navigate the modality/template picker
# Select text modality (first option)
Sleep 1s
Enter
Sleep 2s

# Scene 3: Pick a template (text/chat)
Sleep 1s
Enter
Sleep 2s

# Scene 4: Select model
Sleep 1s
Enter
Sleep 2s

# Scene 5: Watch config generation
Sleep 3s

# Scene 6: Show the generated project
Type "ls my-chatbot/"
Sleep 500ms
Enter
Sleep 2s

# Scene 7: Show the config
Type "head -30 my-chatbot/forge.yaml"
Sleep 500ms
Enter
Sleep 3s
