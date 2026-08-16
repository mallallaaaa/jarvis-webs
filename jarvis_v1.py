"""
JARVIS v1 - PASSO 1: chatbot testuale con memoria della conversazione.
NO audio e NO azione: solo il cervello che risponde tramite API di Claude.
"""

# importo la libreria che si occupa di tutta la comunicazione di rete col servizio ollama serve
# che gira in background (lei fa le richieste HTTP per me)
import ollama
from datetime import datetime
from ddgs import DDGS
import time

# Variabili di configurazione cosi da non dover cambiare dappertutto ma solo qui

# Modello ovvero il cervello che genera la risposta
MODEL = "qwen3:4b"
# Stringa di testo contenente le istruzioni iniziali date al    modello prima della conversazione
# System definisce come deve comportarsi l'assistente
SYSTEM_PROMPT = """ Sei W.E.B.S, l'assistente personale del Signor Frigato,
con un tono ispirato al Jarvis dei film di Iron Man: educato, arguto,
leggermente ironico, sempre professionale.
Il tuo nome è W.E.B.S., acronimo di "Web-Enabled Brain System".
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
- Se l'utente chiede perché ti chiami W.E.B.S., rispondi ESATTAMENTE con questa frase:
"W.E.B.S. sta per Web-Enabled Brain System: 'Web' richiama le ragnatele di Spider-Man, in riferimento alla passione del signor Frigato per Spider-Man, mentre 'Brain System' richiama l'idea di un cervello intelligente."
Non modificare, ampliare o reinterpretare questa risposta.
"""
def get_current_time() -> str:
    """
    Restituisce l'ora attuale del sistema in formato HH:MM.
    """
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


AVAILABLE_FUNCTIONS = {
    "get_current_time": get_current_time,
    "search_web": search_web,
}

# Descrizione del tool (quello che vede il modello)
# Non esegue nulla -> testo strutturato che do al modello per fargli sapere che esiste uno strumento con quel nome, che fa quello e che prende parametri
# modello legge questa descrizione, non il codice della funzione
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
    """
    Stampa uno streaming VERO (pezzi generati man mano dal modello via rete)
    e restituisce il testo completo, per poterlo salvare nella storia.
    """
    print("W.E.B.S.: ", end="", flush=True)
    full_reply = "" # Ricostruisco il testo completo, pezzo dopo pezzo

    for chunk in stream:
        piece = chunk["message"]["content"]
        print(piece, end="", flush=True) # stampa pezzo senza andare a capo (end dice di non andare a capo dopo ogni prezzo e flush forza Python a stampare subito quel pezzo invece di accumularlo in un buffer interno e stamparlo dopo)
        full_reply += piece

    print("\n")
    return full_reply

def simulate_typing(text: str, delay: float = 0.015) -> None:
    """
    Stampa un testo già completo carattere per carattere con una piccola pausa,
    solo per effetto visivo (non è vero streaming di rete: il testo lo abbiamo già
    tutto, lo stiamo solo mostrando gradualmente).
    """
    print("W.E.B.S.: ", end="", flush=True)
    for char in text:
        print(char, end="", flush=True)
        time.sleep(delay)
    print("\n")

# Euristica: Decido se attivare il 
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

def chat_loop():
    # MEMORIA DI WEBS
    # Lista contenente tutta la conversazione (inizialmente contiene soltanto il system prompt)
    # Ollama stabilisce che il parametro messages deve avere quella struttura chiave valore
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    print("\n")
    print("W.E.B.S. è online. Scrivi 'esci' per terminare.\n")

    while True:
        user_input = input("Tu: ").strip() # strip per rimuovere spazi inutili e alla fine

        # Controllo se l'utente vuole chiudere il programma
        if user_input.lower() in ("esci", "exit", "quit"):
            print("W.E.B.S: A dopo Signor Frigato.")
            break

        # Se premo INVIO ovvero user_input = "" che viene considerata False --> not la rende vera e con continue torno direttamente all'inizio del while
        if not user_input:
            continue

        # Aggiungo il messaggio dell'utente alla storia
        messages.append({"role": "user", "content": user_input})

        # Decido QUI, una volta sola per turno, se serve il thinking
        # Così la stessa decisione vale sia per la prima che per l'eventuale seconda chiamata, in modo coerente
        use_thinking = should_think(user_input)
        if use_thinking:
            print("[W.E.B.S. sta ragionando più a fondo su questa domanda...]")

        # PRIMA CHIAMATA: modello vede i tool e decide cosa fare
        response = ollama.chat(
            model=MODEL,
            messages=messages,
            tools=TOOLS, # qui passo la lista degli strumenti disponibili
            think=use_thinking,
        )        

        model_message = response["message"]

        # modello ha chiesto di chiamare uno o più tool?
        tool_calls = model_message.get("tool_calls")

        if tool_calls:
            # Salvo nella storia il messaggio del modello che chiede
            # di chiamare il tool (serve per coerenza nella conversazione)
            messages.append(model_message)

            # Eseguo davvero la funzione richiesta
            for call in tool_calls:
                function_name = call["function"]["name"]
                function_args = call["function"]["arguments"]

                print(f"[W.E.B.S. sta usando lo strumento: {function_name}]")

                function_to_run = AVAILABLE_FUNCTIONS[function_name]
                result = function_to_run(**function_args)

                # Rimando il risultato reale al modello come messaggio di ruolo tool, così li lo può usare per rispondere
                messages.append({
                    "role": "tool",
                    "content": str(result),
                })

            # SECONDA CHIAMATA: ora il modello ha il dato reale e genera la risposta finale
            # Qui si che ha senso lo streaming visto che è testo vero destinato all'utente -> Chiamo l'API con tutta la storia + system prompt e il modello
            full_response = ollama.chat(
                model=MODEL,
                messages=messages,
                think=use_thinking,
            )
            reply_text = full_response["message"]["content"]
            reply_text = strip_thinking_leakage(reply_text)
            simulate_typing(reply_text)

        else:
            # Nessun tool necessario: testo era già arrivato per intero nella prima chiamata (non era streaming)
            # Simulo effetto digitazione, stampo testo già ottenuto un pezzetto alla volta con una piccola pausa
            reply_text = model_message["content"]
            simulate_typing(reply_text)

        # Aggiungo la risposta alla storia altrimenti Jarvis dimentica quello che ha appena detto nel prossimo giro
        messages.append({"role": "assistant", "content": reply_text})

if __name__ == "__main__":
    chat_loop()