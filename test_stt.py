"""
Test STT (Speech-to-Text) isolato.
Obiettivo: verificare che registrazione + trascrizione funzionino,
PRIMA di integrarli nel loop principale di W.E.B.S.
"""

import sounddevice as sd
import numpy as np
from faster_whisper import WhisperModel

DURATION_SECONDS = 5          # quanto registriamo, per ora fisso
SAMPLE_RATE = 16000            # frequenza di campionamento richiesta da Whisper

print("Carico il modello Whisper (la prima volta scarica ~75MB)...")
# "tiny" = il modello piu' leggero e veloce, meno accurato dei fratelli piu' grandi
# device="cpu" perche' non abbiamo una GPU dedicata da sfruttare
# compute_type="int8" riduce ulteriormente il carico computazionale, a costo di
# una piccola perdita di precisione numerica (spesso impercettibile)
model = WhisperModel("tiny", device="cpu", compute_type="int8")
print("Modello pronto.\n")


def record_audio(duration: int, sample_rate: int) -> np.ndarray:
    """Registra dal microfono di default per 'duration' secondi e
    restituisce l'audio come array numpy (formato richiesto da Whisper)."""
    print(f"Registrazione per {duration} secondi... parla ora!")
    audio = sd.rec(
        int(duration * sample_rate),
        samplerate=sample_rate,
        channels=1,          # mono, sufficiente per la voce
        dtype="float32",     # formato numerico richiesto da Whisper
    )
    sd.wait()  # blocca il programma finche' la registrazione non e' finita
    print("Registrazione terminata.\n")
    return audio.flatten()  # da array 2D (n_campioni, 1) a 1D (n_campioni,)


def transcribe(audio: np.ndarray) -> str:
    """Passa l'audio registrato al modello Whisper e restituisce il testo
    trascritto."""
    segments, info = model.transcribe(audio, language="it", initial_prompt="Michele, W.E.B.S., Signor Frigato")
    # 'segments' e' un generatore: ogni "segmento" e' un pezzo di trascrizione
    # con i suoi timestamp. Per un audio breve come il nostro, uniamo tutto
    # in un unico testo.
    full_text = " ".join(segment.text.strip() for segment in segments)
    return full_text


if __name__ == "__main__":
    audio = record_audio(DURATION_SECONDS, SAMPLE_RATE)
    text = transcribe(audio)
    print(f"Hai detto: {text}")