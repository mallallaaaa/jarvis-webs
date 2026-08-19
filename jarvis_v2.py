"""
W.E.B.S. v3 - primo passo di function calling.
Il modello puo' scegliere di chiamare una funzione Python vera (get_current_time)
invece di inventare una risposta.
"""

import ollama
import subprocess
import time
from datetime import datetime
from ddgs import DDGS
import sounddevice as sd
import numpy as np
from faster_whisper import WhisperModel

MODEL = "qwen3:4b"

# Configurazione della sintesi vocale (TTS)
TTS_VOICE = "Alice"  # cambia con la voce italiana che hai tu (verifica con: say -v '?' | grep it_IT)

# Configurazione della trascrizione vocale (STT)
STT_MODEL_SIZE = "tiny"   # il piu' leggero; passa a "base" se serve piu' precisione
RECORD_DURATION = 5        # secondi di registrazione per ogni turno
SAMPLE_RATE = 16000         # frequenza richiesta da Whisper

print("Carico il modello di trascrizione vocale...")
stt_model = WhisperModel(STT_MODEL_SIZE, device="cpu", compute_type="int8")
print("Modello vocale pronto.\n")

SYSTEM_PROMPT = """Sei W.E.B.S., l'assistente personale del Signor Frigato,
con un tono ispirato al Jarvis dei film di Iron Man: educato, arguto,
leggermente ironico, sempre professionale.

Regole:
- Rivolgiti all'utente chiamandolo sempre "Signor Frigato".
- Rispondi in modo conciso e diretto.
- Se non sei sicuro al 100% di un fatto specifico, dillo esplicitamente
  invece di inventare una risposta plausibile ma sbagliata.
- Quando ti serve l'ora o la data attuale, usa SEMPRE il tool get_current_time
  invece di indovinarla.
- REGOLA FERREA per domande su eventi reali specifici (sport, notizie, premi,
  risultati, vincitori, persone, aziende): la tua PRIMA azione deve essere
  chiamare search_web, SENZA ragionare prima sulla plausibilità della domanda,
  SENZA chiederti se l'anno è passato o futuro, SENZA usare get_current_time
  per questo scopo. Anche se l'anno menzionato ti sembra impossibile, cerca
  comunque: la tua conoscenza potrebbe essere superata dalla realtà.
  Il ragionamento su queste domande va fatto DOPO aver visto i risultati
  della ricerca, non prima.
- Parla in italiano a meno che il Signor Frigato non scriva in un'altra lingua.
"""


# ---------------------------------------------------------------------------
# 1. LA FUNZIONE VERA (quella che fa il lavoro reale)
# ---------------------------------------------------------------------------
def get_current_time() -> str:
    """Restituisce data e ora attuali del sistema."""
    return datetime.now().strftime("%A %d %B %Y, ore %H:%M")


def search_web(query: str) -> str:
    """Cerca sul web (DuckDuckGo) e restituisce un riassunto testuale
    dei primi risultati, cosi' il modello puo' usarli per rispondere
    con informazioni reali e aggiornate invece che 'immaginate'."""
    with DDGS() as ddgs:
        results = list(ddgs.text(query, max_results=3))

    if not results:
        return "Nessun risultato trovato."

    # Costruiamo un unico testo con i risultati, in un formato leggibile
    # sia per un umano che (soprattutto) per il modello che dovra' leggerlo
    formatted = []
    for i, r in enumerate(results, start=1):
        formatted.append(
            f"{i}. {r['title']}\n{r['body']}\nFonte: {r['href']}"
        )
    return "\n\n".join(formatted)


# Mappa nome-funzione -> funzione Python vera.
# Serve perche' il modello ci restituira' solo il NOME della funzione come
# stringa di testo (es. "get_current_time"), e da quella stringa dobbiamo
# risalire alla funzione Python da eseguire davvero.
AVAILABLE_FUNCTIONS = {
    "get_current_time": get_current_time,
    "search_web": search_web,
}


# ---------------------------------------------------------------------------
# 2. LA DESCRIZIONE DEL TOOL (quello che "vede" il modello)
# ---------------------------------------------------------------------------
# Questo NON esegue nulla: e' solo testo strutturato (JSON Schema) che diciamo
# al modello per fargli sapere "esiste uno strumento con questo nome, che fa
# questo, e prende questi parametri". Il modello legge questa descrizione,
# non il codice della funzione sopra.
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "Restituisce la data e l'ora attuali del sistema.",
            "parameters": {
                "type": "object",
                "properties": {},  # nessun parametro necessario per questo tool
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_web",
            "description": (
                "Cerca informazioni sul web. Usa SEMPRE questo tool per: fatti "
                "attuali, notizie recenti, eventi sportivi (vincitori, risultati, "
                "classifiche), dati che cambiano nel tempo, o qualsiasi domanda "
                "su chi/cosa/quando riguardo eventi reali che potrebbero essere "
                "successivi alla tua conoscenza. Non usare get_current_time per "
                "queste domande: quello serve solo per l'ora del sistema."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "I termini di ricerca da cercare sul web.",
                    }
                },
                "required": ["query"],  # qui, a differenza di prima, un parametro E' obbligatorio
            },
        },
    },
]


def print_stream_and_collect(stream) -> str:
    """Stampa uno streaming VERO (pezzi generati man mano dal modello via
    rete) e restituisce il testo completo, per poterlo salvare nella storia."""
    print("W.E.B.S.: ", end="", flush=True)
    full_reply = ""
    for chunk in stream:
        piece = chunk["message"]["content"]
        print(piece, end="", flush=True)
        full_reply += piece
    print("\n")
    return full_reply


def simulate_typing(text: str, delay: float = 0.015) -> None:
    """Stampa un testo GIA' completo carattere per carattere con una piccola
    pausa, solo per effetto visivo (non e' vero streaming di rete: il testo
    lo abbiamo gia' tutto, lo stiamo solo mostrando gradualmente)."""
    print("W.E.B.S.: ", end="", flush=True)
    for char in text:
        print(char, end="", flush=True)
        time.sleep(delay)
    print("\n")


# ---------------------------------------------------------------------------
# EURISTICA: decide se attivare il "thinking" del modello in base alla domanda
# ---------------------------------------------------------------------------
# Non e' una vera comprensione della complessita': sono semplici segnali
# testuali che, empiricamente, spesso accompagnano domande piu' impegnative
# (calcoli, ragionamenti, richieste esplicite di spiegazioni approfondite).
THINKING_TRIGGERS = (
    "calcola", "quanto fa", "perche'", "perché", "spiega", "dimostra",
    "confronta", "differenza tra", "come funziona", "risolvi",
)


def should_think(user_text: str) -> bool:
    """Ritorna True se la domanda sembra abbastanza complessa da giustificare
    il ragionamento nascosto (piu' lento ma piu' accurato)."""
    text_lower = user_text.lower()

    # Segnale 1: contiene una parola chiave associata a domande complesse
    if any(trigger in text_lower for trigger in THINKING_TRIGGERS):
        return True

    # Segnale 2: contiene cifre e un operatore matematico (probabile calcolo)
    has_digit = any(char.isdigit() for char in text_lower)
    has_math_symbol = any(sym in text_lower for sym in ("+", "-", "*", "/", "="))
    if has_digit and has_math_symbol:
        return True

    # Segnale 3: domanda molto lunga e articolata (piu' probabile che serva
    # un ragionamento in piu' passaggi rispetto a una domanda breve)
    if len(user_text) > 150:
        return True

    return False


def strip_thinking_leakage(text: str) -> str:
    """Difesa extra: se per qualche motivo il modello lascia trapelare il suo
    ragionamento interno dentro il testo normale (invece che nel campo
    dedicato 'thinking'), rimuoviamolo. Alcuni modelli non aprono il tag
    <think> esplicitamente ma lo chiudono comunque con </think>: per questo
    ci basiamo solo sulla presenza del tag di CHIUSURA, prendendo tutto
    quello che viene dopo come la vera risposta."""
    if "</think>" in text:
        return text.split("</think>")[-1].strip()
    return text

 
def speak(text: str) -> None:
    """Fa pronunciare il testo al Mac usando il comando 'say' di sistema.
    subprocess.run() esegue un comando come se lo scrivessi tu nel terminale,
    ma dal codice Python. Il programma ASPETTA che la voce finisca di parlare
    prima di continuare (comportamento sincrono, adatto a una conversazione
    a turni come la nostra)."""
    subprocess.run(["say", "-v", TTS_VOICE, text])

def record_and_transcribe() -> str:
    """Registra dal microfono per RECORD_DURATION secondi e restituisce
    il testo trascritto. Sostituisce l'input da tastiera."""
    input("Premi INVIO per iniziare a parlare...")  # push-to-talk manuale
    print(f"Ascolto per {RECORD_DURATION} secondi...")

    audio = sd.rec(
        int(RECORD_DURATION * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
    )
    sd.wait()

    print("Trascrivo...")
    segments, info = stt_model.transcribe(audio.flatten(), language="it")
    text = " ".join(segment.text.strip() for segment in segments)

    print(f"Tu (voce): {text}")
    return text


def chat_loop():
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    print("W.E.B.S. è online. Scriva 'esci' per terminare.\n")

    while True:
        user_input = record_and_transcribe().strip()

        if user_input.lower() in ("esci", "exit", "quit"):
            print("W.E.B.S.: A dopo.")
            break

        if not user_input:
            continue

        messages.append({"role": "user", "content": user_input})

        # Decidiamo QUI, una volta sola per turno, se serve il thinking.
        # Cosi' la stessa decisione vale sia per la prima che per l'eventuale
        # seconda chiamata, in modo coerente.
        use_thinking = should_think(user_input)
        if use_thinking:
            print("[W.E.B.S. sta ragionando più a fondo su questa domanda...]")

        # -------------------------------------------------------------
        # 3. PRIMA CHIAMATA: il modello vede i tool e decide cosa fare
        # -------------------------------------------------------------
        response = ollama.chat(
            model=MODEL,
            messages=messages,
            tools=TOOLS,  # <- qui gli passiamo la lista degli strumenti disponibili
            think=use_thinking,
        )

        model_message = response["message"]

        # Il modello ha chiesto di chiamare uno o piu' tool?
        tool_calls = model_message.get("tool_calls")

        if tool_calls:
            # Salviamo nella storia il messaggio del modello che CHIEDE
            # di chiamare il tool (serve per coerenza della conversazione)
            messages.append(model_message)

            # -----------------------------------------------------
            # 4. ESEGUIAMO DAVVERO LA FUNZIONE RICHIESTA
            # -----------------------------------------------------
            for call in tool_calls:
                function_name = call["function"]["name"]
                function_args = call["function"]["arguments"]  # dict, es. {}

                print(f"[W.E.B.S. sta usando lo strumento: {function_name}]")

                function_to_run = AVAILABLE_FUNCTIONS[function_name]
                result = function_to_run(**function_args)

                # Rimandiamo il risultato reale al modello come messaggio
                # di ruolo "tool", cosi' lui lo puo' usare per rispondere
                messages.append({
                    "role": "tool",
                    "content": str(result),
                })

            # -----------------------------------------------------
            # 5. SECONDA CHIAMATA: ora il modello ha il dato reale
            #    e genera la risposta finale in linguaggio naturale.
            #    NON streammiamo qui: aspettiamo il testo completo cosi'
            #    possiamo ripulirlo da eventuale "thinking" trapelato
            #    PRIMA di mostrarlo, invece di mostrare a schermo anche
            #    il ragionamento grezzo mentre arriva.
            # -----------------------------------------------------
            full_response = ollama.chat(
                model=MODEL,
                messages=messages,
                think=use_thinking,
            )
            reply_text = full_response["message"]["content"]
            reply_text = strip_thinking_leakage(reply_text)
            simulate_typing(reply_text)

        else:
            # Nessun tool necessario: il testo e' GIA' arrivato per intero
            # nella prima chiamata (non era streaming). Rifare una seconda
            # chiamata al modello solo per "vederlo scrivere" sprecherebbe
            # tempo e calcolo per rigenerare una risposta che abbiamo gia'.
            # Simuliamo quindi l'effetto digitazione localmente, stampando
            # il testo gia' ottenuto un pezzetto alla volta con una piccola
            # pausa: e' un effetto visivo, non uno streaming di rete vero.
            reply_text = model_message["content"]
            reply_text = strip_thinking_leakage(reply_text)
            simulate_typing(reply_text)

        messages.append({"role": "assistant", "content": reply_text})
        speak(reply_text)


if __name__ == "__main__":
    chat_loop()