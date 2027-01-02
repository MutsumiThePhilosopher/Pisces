$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$utf8 = [System.Text.UTF8Encoding]::new($false)
[Console]::InputEncoding = $utf8
[Console]::OutputEncoding = $utf8
$words = [string[]]([Console]::In.ReadToEnd() | ConvertFrom-Json)
$engineInfo = [System.Speech.Recognition.SpeechRecognitionEngine]::InstalledRecognizers() |
    Where-Object { $_.Culture.Name -eq 'zh-CN' } | Select-Object -First 1
if (-not $engineInfo) { throw 'An installed zh-CN Windows speech recognizer is required.' }
$synth = [System.Speech.Synthesis.SpeechSynthesizer]::new()
$recognizer = [System.Speech.Recognition.SpeechRecognitionEngine]::new($engineInfo)
try {
    $voice = $synth.GetInstalledVoices() | Where-Object { $_.VoiceInfo.Culture.Name -eq 'zh-CN' } |
        Select-Object -First 1
    if (-not $voice) { throw 'An installed zh-CN Windows voice is required.' }
    $synth.SelectVoice($voice.VoiceInfo.Name)
    $choices = [System.Speech.Recognition.Choices]::new($words)
    $builder = [System.Speech.Recognition.GrammarBuilder]::new()
    $builder.Culture = $engineInfo.Culture
    $builder.Append($choices)
    $recognizer.LoadGrammar([System.Speech.Recognition.Grammar]::new($builder))
    $spoken = [ordered]@{}
    foreach ($word in $words) {
        $audio = [System.IO.MemoryStream]::new()
        try {
            $synth.SetOutputToWaveStream($audio)
            $synth.Speak($word)
            $synth.SetOutputToNull()
            $audio.Position = 0
            $recognizer.SetInputToWaveStream($audio)
            $match = $recognizer.Recognize()
            $spoken[$word] = if ($null -ne $match) { $match.Text } else { $null }
        }
        finally {
            $recognizer.SetInputToNull()
            $audio.Dispose()
        }
    }
    $spoken | ConvertTo-Json -Compress
}
finally {
    $recognizer.Dispose()
    $synth.Dispose()
}
