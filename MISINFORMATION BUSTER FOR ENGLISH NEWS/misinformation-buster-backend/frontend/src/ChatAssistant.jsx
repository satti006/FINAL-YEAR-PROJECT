import { useEffect, useRef, useState } from "react";
import { apiRequest } from "./apiClient.js";

const copy = {
  en: {
    open: "Open AI assistant",
    close: "Close assistant",
    title: "News assistant",
    subtitle: "Ask about your analysis or misinformation",
    welcome: "I can explain your latest analysis and share practical media-literacy guidance. The app's signals are not a fact check.",
    placeholder: "Ask a question...",
    send: "Send message",
    thinking: "Thinking...",
    clear: "New chat",
    privacy: "Your messages and current analysis are sent to Gemini to generate replies. Chats are not saved by this app.",
    error: "The assistant could not reply. Please try again.",
  },
  ur: {
    open: "AI معاون کھولیں",
    close: "معاون بند کریں",
    title: "خبروں کا معاون",
    subtitle: "تجزیے یا غلط معلومات کے بارے میں پوچھیں",
    welcome: "میں آپ کے تازہ ترین تجزیے کی وضاحت اور میڈیا خواندگی سے متعلق رہنمائی دے سکتا ہوں۔ ایپ کے اشارے حقائق کی جانچ نہیں ہیں۔",
    placeholder: "اپنا سوال لکھیں...",
    send: "پیغام بھیجیں",
    thinking: "سوچ رہا ہے...",
    clear: "نئی گفتگو",
    privacy: "جواب کے لیے آپ کے پیغامات اور موجودہ تجزیہ Gemini کو بھیجے جاتے ہیں۔ یہ ایپ گفتگو محفوظ نہیں کرتی۔",
    error: "معاون جواب نہیں دے سکا۔ دوبارہ کوشش کریں۔",
  },
  ps: {
    open: "د AI مرستیال پرانیزئ",
    close: "مرستیال وتړئ",
    title: "د خبرونو مرستیال",
    subtitle: "د خپل تحلیل یا ناسم معلوماتو په اړه پوښتنه وکړئ",
    welcome: "زه ستاسو د وروستي تحلیل په تشریح او د رسنیو د سواد په اړه لارښوونه کې مرسته کولی شم. د اپ نښې د حقیقت‌موندنې پایله نه ده.",
    placeholder: "خپله پوښتنه ولیکئ...",
    send: "پیغام واستوئ",
    thinking: "فکر کوي...",
    clear: "نوې خبرې",
    privacy: "ستاسو پیغامونه او اوسنی تحلیل د ځواب جوړولو لپاره Gemini ته لېږل کېږي. دا اپ خبرې نه ساتي.",
    error: "مرستیال ځواب ورنه کړ. بیا هڅه وکړئ.",
  },
  roman: {
    open: "AI Assistant kholein",
    close: "Assistant band karein",
    title: "News Assistant",
    subtitle: "Apne tajziye ya fake news ke baray mein poochein",
    welcome: "Main aap ke tajziye, ELA image forensics, video transcript, aur live RAG saboot ki wazahat kar sakta hoon.",
    placeholder: "Apna sawal likhein...",
    send: "Bhejein",
    thinking: "Soch raha hai...",
    clear: "Nayi chat",
    privacy: "Jawab ke liye aap ke messages aur current analysis Gemini ko bheje jaate hain.",
    error: "Assistant jawab nahi de saka. Dobara koshish karein.",
  },
};

function analysisContextFrom(result) {
  if (!result) return null;
  return {
    verdict: result.verdict,
    confidence: result.confidence,
    score: result.score,
    risk_level: result.risk_level,
    language: result.language,
    input_mode: result.input_mode || "text",
    title: result.title || null,
    excerpt: result.excerpt || null,
    source_domain: result.source_domain || null,
    flagged_sentences: (result.flagged_sentences || [])
      .map((item) => item.sentence)
      .slice(0, 8),
    xai_summary: result.xai_summary || null,
    rag_verdict: result.rag_verdict || null,
  };
}

export default function ChatAssistant({ token, currentAnalysis, language = "en", onUnauthorized }) {
  const [open, setOpen] = useState(false);
  const [messages, setMessages] = useState([]);
  const [draft, setDraft] = useState("");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const endOfMessagesRef = useRef(null);
  const t = copy[language] || copy.en;

  useEffect(() => {
    endOfMessagesRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading, open]);

  async function sendMessage(event) {
    event.preventDefault();
    const content = draft.trim();
    if (!content || loading) return;

    const previousMessages = messages;
    const nextMessages = [...messages, { role: "user", content }].slice(-12);
    setMessages(nextMessages);
    setDraft("");
    setError("");
    setLoading(true);
    try {
      const response = await apiRequest("chat", {
        method: "POST",
        token,
        body: {
          messages: nextMessages,
          language,
          current_analysis: analysisContextFrom(currentAnalysis),
        },
      });
      setMessages([...nextMessages, { role: "assistant", content: response.reply }].slice(-12));
    } catch (requestError) {
      setMessages(previousMessages);
      setDraft(content);
      if (requestError.message.toLowerCase().includes("sign in") || requestError.message.toLowerCase().includes("session")) {
        onUnauthorized();
        return;
      }
      setError(requestError.message || t.error);
    } finally {
      setLoading(false);
    }
  }

  function startNewChat() {
    setMessages([]);
    setError("");
    setDraft("");
  }

  return (
    <div className="chat-assistant" dir={language === "ur" || language === "ps" ? "rtl" : "ltr"}>
      {open && (
        <section className="chat-panel" id="news-assistant-panel" aria-label={t.title}>
          <div className="chat-header">
            <div>
              <strong>{t.title}</strong>
              <span>{t.subtitle}</span>
            </div>
            <div className="chat-header-actions">
              <button type="button" className="chat-text-button" onClick={startNewChat} disabled={loading}>{t.clear}</button>
              <button type="button" className="chat-close-button" onClick={() => setOpen(false)} aria-label={t.close}>×</button>
            </div>
          </div>
          <div className="chat-messages" aria-live="polite">
            {messages.length === 0 && <p className="chat-welcome">{t.welcome}</p>}
            {messages.map((message, index) => (
              <p className={`chat-message ${message.role}`} key={`${message.role}-${index}`}>{message.content}</p>
            ))}
            {loading && <p className="chat-message assistant chat-loading">{t.thinking}</p>}
            <div ref={endOfMessagesRef} />
          </div>
          <p className="chat-privacy">{t.privacy}</p>
          {error && <p className="chat-error" role="alert">{error}</p>}
          <form className="chat-composer" onSubmit={sendMessage}>
            <textarea
              value={draft}
              onChange={(event) => setDraft(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === "Enter" && !event.shiftKey) {
                  event.preventDefault();
                  event.currentTarget.form?.requestSubmit();
                }
              }}
              placeholder={t.placeholder}
              aria-label={t.placeholder}
              maxLength={2000}
              rows={2}
            />
            <button type="submit" disabled={loading || !draft.trim()} aria-label={t.send}>➤</button>
          </form>
        </section>
      )}
      <button
        type="button"
        className="chat-launcher"
        aria-label={open ? t.close : t.open}
        aria-expanded={open}
        aria-controls="news-assistant-panel"
        onClick={() => setOpen((isOpen) => !isOpen)}
      >
        <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
          <path d="M21 11.5a8.4 8.4 0 0 1-.9 3.8 8.5 8.5 0 0 1-7.6 4.7 8.4 8.4 0 0 1-3.8-.9L3 21l1.9-5.7a8.4 8.4 0 0 1-.9-3.8 8.5 8.5 0 0 1 4.7-7.6 8.4 8.4 0 0 1 3.8-.9h.5a8.5 8.5 0 0 1 8 8v.5Z" />
        </svg>
        <span className="chat-launcher-label">Chatbot</span>
      </button>
    </div>
  );
}
