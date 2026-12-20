import { useEffect, useState } from "react";
import AnalysisBreakdown from "./AnalysisBreakdown.jsx";
import ChatAssistant from "./ChatAssistant.jsx";
import Dashboard from "./Dashboard.jsx";
import { apiRequest, downloadBlob } from "./apiClient.js";

const languages = [
  { code: "en", label: "English" },
  { code: "ur", label: "اردو" },
  { code: "ps", label: "پښتو" },
  { code: "roman", label: "Roman Urdu" },
];

const translations = {
  en: {
    service: "AI analysis engine online", how: "How it works", eyebrow: "A clearer view of the news",
    headline: "Read between", headlineEnd: "the headlines.", hero: "Get an AI-powered credibility signal for a news article. Know what you’re reading before you share it.",
    welcome: "Welcome back", createAccount: "Create your account", verifyTitle: "Verify your email",
    signInHelp: "Sign in to analyze news articles.", registerHelp: "Register to save your account and start checking news.",
    forgotPassword: "Forgot password?", forgotHelp: "Enter your account email. If an account exists, you can reset its password using a code sent by email.",
    resetPassword: "Reset password", resetHelp: "Enter the six-digit code sent to your email and choose a new password.",
    sendResetCode: "Send reset code", resendResetCode: "Resend reset code",
    newPassword: "New password", resetRequestSent: "If an account exists, check its email for a reset code. Requests are limited to once per minute; check Spam/Junk too.",
    passwordResetDone: "Password reset. Sign in with your new password.",
    showPassword: "Show", hidePassword: "Hide",
    verifyHelp: "Enter the six-digit code sent to", email: "Email address", password: "Password",
    mobile: "Mobile number (optional)", code: "Verification code", signIn: "Sign in", signUp: "Create account",
    verify: "Verify and continue", resend: "Resend code", needAccount: "New here? Create an account",
    haveAccount: "Already registered? Sign in", backToLogin: "Back to sign in", signOut: "Sign out",
    chooseLanguage: "Interface language", startAnalysis: "START AN ANALYSIS", analyzerTitle: "What would you like to check?",
    private: "Private & secure", analysisType: "Analysis type", articleUrl: "Article URL", pasteText: "Paste text",
    articleLink: "ARTICLE LINK", articleText: "ARTICLE TEXT", urlPlaceholder: "https://news-site.com/article",
    textPlaceholder: "Paste the article text you want to check...", extractText: "We’ll extract the article text for you.",
    supportsHttp: "Supports http & https", minChars: "At least 30 characters to get started.", maxChars: "Maximum 50,000 characters.",
    chars: "characters", analyze: "Analyze credibility", analyzing: "Analyzing article…",
    modelNote: "Multilingual XLM-R model; language-specific validation is not documented. A helpful signal, not a final verdict.",
    resultTitle: "YOUR RESULTS", clarity: "Clarity starts here.", resultHelp: "Your analysis will appear here, with a credibility signal and confidence score.",
    clearVerdict: "Clear, easy-to-read verdict", articleContext: "Article context at a glance",
    inProgress: "ANALYSIS IN PROGRESS", closer: "Taking a closer look…", reviewing: "Our model is reviewing the article. This may take a moment.",
    complete: "ANALYSIS COMPLETE", credible: "Likely credible", misinformation: "Potential misinformation",
    needMoreEvidence: "Not enough evidence for a verdict",
    realText: "The model found signals more consistent with reliable news.", fakeText: "The model found signals that may be associated with unreliable news.",
    unverifiedText: "The model score is near its decision boundary. Check independent sources before drawing a conclusion.",
    confidence: "Model score (not calibrated)", article: "ARTICLE", disclaimer: "AI results can be wrong. Verify important claims with trusted sources.",
    checkAnother: "Check another article", howHeading: "Simple to use. Easy to understand.",
    howKicker: "BUILT FOR A MORE INFORMED YOU", step1: "Share an article", step1Text: "Paste a news link or the text you’d like to check.",
    step2: "AI reviews the content", step2Text: "A language model looks for patterns in the article.",
    step3: "Get a credibility signal", step3Text: "See a clear result and its model confidence score.",
    footer: "Think critically. Share responsibly.", footerMeta: "An AI-powered research tool",
    selectArticleLanguage: "ARTICLE LANGUAGE", languageAuto: "Choose language", languageEnglish: "English",
    languageUrdu: "Urdu", languagePashto: "Pashto", languageRoman: "Roman Urdu / Pashto", codeSent: "A verification code was sent to your email address.",
    codeResent: "A new verification code was sent to your email address.",
    imageTab: "Image / Screenshot", videoTab: "Video / Reel",
    imageLabel: "NEWS SCREENSHOT OR TV TICKER", videoLabel: "UPLOAD VIDEO CLIP OR PASTE REEL URL",
    imageHelp: "Supports PNG, JPG, WEBP up to 15 MB (Urdu/Pashto/English OCR + ELA forensics).",
    videoHelp: "Upload MP4/WEBM/MOV (max 60 MB) or paste a YouTube/TikTok/Facebook Reel URL.",
    videoUrlPlaceholder: "https://www.youtube.com/watch?v=... or TikTok/Reel link",
    chooseImage: "Choose screenshot image", chooseVideo: "Choose video clip",
  },
  ur: {
    service: "مصنوعی ذہانت کا تجزیہ فعال ہے", how: "یہ کیسے کام کرتا ہے", eyebrow: "خبروں کو بہتر انداز میں سمجھیں",
    headline: "سرخیوں سے آگے", headlineEnd: "خبر کو پرکھیں۔", hero: "خبروں کے مضمون کی ساکھ کا مصنوعی ذہانت سے اشارہ حاصل کریں۔ شیئر کرنے سے پہلے جانیں کہ آپ کیا پڑھ رہے ہیں۔",
    welcome: "خوش آمدید", createAccount: "اپنا اکاؤنٹ بنائیں", verifyTitle: "اپنے ای میل کی تصدیق کریں",
    signInHelp: "خبروں کا تجزیہ کرنے کے لیے سائن اِن کریں۔", registerHelp: "اکاؤنٹ بنائیں اور خبروں کی جانچ شروع کریں۔",
    forgotPassword: "پاس ورڈ بھول گئے؟", forgotHelp: "اپنا ای میل درج کریں۔ اگر اکاؤنٹ موجود ہے تو ای میل پر بھیجے گئے کوڈ سے پاس ورڈ ری سیٹ کریں۔",
    resetPassword: "پاس ورڈ ری سیٹ کریں", resetHelp: "ای میل پر بھیجا گیا چھ ہندسوں کا کوڈ درج کریں اور نیا پاس ورڈ منتخب کریں۔",
    sendResetCode: "ری سیٹ کوڈ بھیجیں", resendResetCode: "ری سیٹ کوڈ دوبارہ بھیجیں",
    newPassword: "نیا پاس ورڈ", resetRequestSent: "اگر اکاؤنٹ موجود ہے تو ری سیٹ کوڈ کے لیے ای میل دیکھیں۔ درخواستیں ایک منٹ میں ایک بار کی جا سکتی ہیں؛ اسپام فولڈر بھی دیکھیں۔",
    passwordResetDone: "پاس ورڈ ری سیٹ ہوگیا۔ نئے پاس ورڈ سے سائن اِن کریں۔",
    showPassword: "دکھائیں", hidePassword: "چھپائیں",
    verifyHelp: "اس پتے پر بھیجا گیا چھ ہندسوں کا کوڈ درج کریں:", email: "ای میل", password: "پاس ورڈ",
    mobile: "موبائل نمبر (اختیاری)", code: "تصدیقی کوڈ", signIn: "سائن اِن", signUp: "اکاؤنٹ بنائیں",
    verify: "تصدیق کرکے جاری رکھیں", resend: "کوڈ دوبارہ بھیجیں", needAccount: "نئے صارف ہیں؟ اکاؤنٹ بنائیں",
    haveAccount: "پہلے سے اکاؤنٹ ہے؟ سائن اِن کریں", backToLogin: "سائن اِن پر واپس جائیں", signOut: "سائن آؤٹ",
    chooseLanguage: "انٹرفیس کی زبان", startAnalysis: "تجزیہ شروع کریں", analyzerTitle: "آپ کیا جانچنا چاہتے ہیں؟",
    private: "محفوظ اور نجی", analysisType: "تجزیے کی قسم", articleUrl: "مضمون کا لنک", pasteText: "متن پیسٹ کریں",
    articleLink: "مضمون کا لنک", articleText: "مضمون کا متن", urlPlaceholder: "https://news-site.com/article",
    textPlaceholder: "وہ مضمون یہاں پیسٹ کریں جس کی جانچ کرنی ہے...", extractText: "ہم مضمون کا متن حاصل کریں گے۔",
    supportsHttp: "http اور https دونوں", minChars: "کم از کم 30 حروف درکار ہیں۔", maxChars: "زیادہ سے زیادہ 50,000 حروف۔",
    chars: "حروف", analyze: "ساکھ کا تجزیہ کریں", analyzing: "مضمون کا تجزیہ جاری ہے…",
    modelNote: "کثیر لسانی XLM-R ماڈل؛ ہر زبان کے لیے توثیق دستیاب نہیں۔ یہ صرف ایک اشارہ ہے، حتمی فیصلہ نہیں۔",
    resultTitle: "آپ کے نتائج", clarity: "وضاحت یہاں سے شروع ہوتی ہے۔", resultHelp: "تجزیے کا نتیجہ اور اعتماد کا اسکور یہاں دکھایا جائے گا۔",
    clearVerdict: "واضح اور آسان نتیجہ", articleContext: "مضمون کا مختصر سیاق",
    inProgress: "تجزیہ جاری ہے", closer: "مزید باریک بینی سے دیکھ رہے ہیں…", reviewing: "ماڈل مضمون کا جائزہ لے رہا ہے۔ اس میں کچھ وقت لگ سکتا ہے۔",
    complete: "تجزیہ مکمل", credible: "غالباً قابلِ اعتماد", misinformation: "ممکنہ غلط معلومات",
    needMoreEvidence: "فیصلے کے لیے کافی شواہد نہیں",
    realText: "ماڈل کو قابلِ اعتماد خبروں سے ملتے جلتے اشارے ملے۔", fakeText: "ماڈل کو غیر معتبر خبروں سے ملتے جلتے اشارے ملے۔",
    unverifiedText: "ماڈل کا اسکور فیصلے کی حد کے قریب ہے۔ نتیجہ نکالنے سے پہلے آزاد ذرائع دیکھیں۔",
    confidence: "ماڈل اسکور (غیر کیلیبریٹڈ)", article: "مضمون", disclaimer: "مصنوعی ذہانت کے نتائج غلط ہو سکتے ہیں۔ اہم دعووں کی معتبر ذرائع سے تصدیق کریں۔",
    checkAnother: "دوسرے مضمون کی جانچ کریں", howHeading: "آسان استعمال، واضح نتیجہ۔",
    howKicker: "زیادہ باخبر رہنے کے لیے", step1: "مضمون شیئر کریں", step1Text: "خبری لنک یا مضمون کا متن پیسٹ کریں۔",
    step2: "مصنوعی ذہانت جائزہ لے گی", step2Text: "ماڈل مضمون میں مختلف نمونے تلاش کرتا ہے۔",
    step3: "ساکھ کا اشارہ حاصل کریں", step3Text: "واضح نتیجہ اور اعتماد کا اسکور دیکھیں۔",
    footer: "تنقیدی سوچیں، ذمہ داری سے شیئر کریں۔", footerMeta: "مصنوعی ذہانت پر مبنی تحقیقی ٹول",
    selectArticleLanguage: "مضمون کی زبان", languageAuto: "زبان منتخب کریں", languageEnglish: "انگریزی",
    languageUrdu: "اردو", languagePashto: "پشتو", languageRoman: "رومن اردو", codeSent: "تصدیقی کوڈ آپ کے ای میل پتے پر بھیج دیا گیا ہے۔",
    codeResent: "نیا تصدیقی کوڈ آپ کے ای میل پتے پر بھیج دیا گیا ہے۔",
    imageTab: "تصویر / اسکرین شاٹ", videoTab: "ویڈیو / ریل",
    imageLabel: "خبر کا اسکرین شاٹ یا ٹی وی ٹکر", videoLabel: "ویڈیو اپ لوڈ کریں یا ریل لنک پیسٹ کریں",
    imageHelp: "PNG، JPG، WEBP (15 MB تک) — اردو/پشتو/انگریزی OCR اور ELA فورنزکس۔",
    videoHelp: "MP4/WEBM/MOV اپ لوڈ کریں یا YouTube/TikTok/Facebook ریل لنک پیسٹ کریں۔",
    videoUrlPlaceholder: "https://www.youtube.com/watch?v=... یا TikTok/Reel لنک",
    chooseImage: "تصویر منتخب کریں", chooseVideo: "ویڈیو منتخب کریں",
  },
  ps: {
    service: "د مصنوعي ځیرکتیا شننه فعاله ده", how: "دا څنګه کار کوي", eyebrow: "خبرونه په روښانه توګه وپېژنئ",
    headline: "د سرلیکونو تر شا", headlineEnd: "خبرونه وڅېړئ.", hero: "د خبر د اعتبار په اړه د مصنوعي ځیرکتیا نښه ترلاسه کړئ. د شریکولو مخکې پوه شئ چې څه لولئ.",
    welcome: "بیا ښه راغلاست", createAccount: "خپل حساب جوړ کړئ", verifyTitle: "خپل برېښنالیک تایید کړئ",
    signInHelp: "د خبرونو د شننې لپاره ننوځئ.", registerHelp: "حساب جوړ کړئ او د خبرونو ارزونه پیل کړئ.",
    forgotPassword: "پاسورډ مو هېر کړی؟", forgotHelp: "خپل برېښنالیک ولیکئ. که حساب موجود وي، د برېښنالیک له لارې د کوډ په کارولو پاسورډ بیا تنظیم کړئ.",
    resetPassword: "پاسورډ بیا تنظیم کړئ", resetHelp: "خپل برېښنالیک ته لېږل شوی شپږ عددي کوډ او نوی پاسورډ دننه کړئ.",
    sendResetCode: "د بیا تنظیم کوډ ولېږئ", resendResetCode: "د بیا تنظیم کوډ بیا ولېږئ",
    newPassword: "نوی پاسورډ", resetRequestSent: "که حساب موجود وي، د بیا تنظیم کوډ لپاره برېښنالیک وګورئ. غوښتنه په هره دقیقه کې یو ځل کېدای شي؛ سپام هم وګورئ.",
    passwordResetDone: "پاسورډ بیا تنظیم شو. له نوي پاسورډ سره ننوځئ.",
    showPassword: "ښکاره", hidePassword: "پټ",
    verifyHelp: "دې برېښنالیک ته لېږل شوی شپږ عددي کوډ ولیکئ:", email: "برېښنالیک", password: "پټنوم",
    mobile: "د موبایل شمېره (اختیاري)", code: "د تایید کوډ", signIn: "ننوتل", signUp: "حساب جوړول",
    verify: "تایید او دوام", resend: "کوډ بیا ولېږئ", needAccount: "نوی یاست؟ حساب جوړ کړئ",
    haveAccount: "حساب لرئ؟ ننوزئ", backToLogin: "ننوتلو ته بېرته ستنېدل", signOut: "وتل",
    chooseLanguage: "د انٹرفېس ژبه", startAnalysis: "شننه پیل کړئ", analyzerTitle: "څه ارزول غواړئ؟",
    private: "خوندي او شخصي", analysisType: "د شننې ډول", articleUrl: "د مقالې لینک", pasteText: "متن ونښلوئ",
    articleLink: "د مقالې لینک", articleText: "د مقالې متن", urlPlaceholder: "https://news-site.com/article",
    textPlaceholder: "د ارزونې لپاره د مقالې متن دلته ونښلوئ...", extractText: "موږ به د مقالې متن راوباسو.",
    supportsHttp: "http او https ملاتړ کوي", minChars: "لږ تر لږه ۳۰ توري اړین دي.", maxChars: "تر ټولو زیات ۵۰٬۰۰۰ توري.",
    chars: "توري", analyze: "اعتبار وارزوئ", analyzing: "د مقالې شننه روانه ده…",
    modelNote: "څو ژبی XLM-R ماډل؛ د ژبو ځانګړې ارزونه نه ده خپره شوې. دا یوازې یوه نښه ده، وروستۍ پرېکړه نه ده.",
    resultTitle: "ستاسو پایلې", clarity: "روښانتیا له دې ځایه پیلېږي.", resultHelp: "د شننې پایله او د باور کچه به دلته ښکاره شي.",
    clearVerdict: "روښانه او اسانه پایله", articleContext: "د مقالې لنډه زمینه",
    inProgress: "شننه روانه ده", closer: "په غور یې څېړو…", reviewing: "ماډل د مقالې ارزونه کوي. لږ وخت نیولی شي.",
    complete: "شننه بشپړه شوه", credible: "ښایي د باور وړ وي", misinformation: "احتمالي ناسم معلومات",
    needMoreEvidence: "د پرېکړې لپاره کافي شواهد نشته",
    realText: "ماډل د باوري خبرونو په څېر نښې وموندلې.", fakeText: "ماډل د نامعتبر خبرونو په څېر نښې وموندلې.",
    unverifiedText: "د ماډل نمره د پرېکړې پولې ته نږدې ده. تر پایلې مخکې خپلواک باوري سرچینې وګورئ.",
    confidence: "د ماډل نمره (نه ده کالیبره شوې)", article: "مقاله", disclaimer: "د مصنوعي ځیرکتیا پایلې ناسمې کېدای شي. مهمې ادعاوې له باوري سرچینو سره تایید کړئ.",
    checkAnother: "بله مقاله وڅېړئ", howHeading: "کارول یې اسانه دي، پایله یې روښانه ده.",
    howKicker: "د لا باخبره اوسېدو لپاره", step1: "یوه مقاله شریکه کړئ", step1Text: "د خبر لینک یا د مقالې متن ونښلوئ.",
    step2: "مصنوعي ځیرکتیا یې ارزوي", step2Text: "ژبنی ماډل په مقاله کې بېلابېلې نښې لټوي.",
    step3: "د اعتبار نښه ترلاسه کړئ", step3Text: "روښانه پایله او د باور کچه وګورئ.",
    footer: "انتقادي فکر وکړئ، په مسؤلیت یې شریک کړئ.", footerMeta: "د مصنوعي ځیرکتیا څېړنیزه وسیله",
    selectArticleLanguage: "د مقالې ژبه", languageAuto: "ژبه وټاکئ", languageEnglish: "انګلیسي",
    languageUrdu: "اردو", languagePashto: "پښتو", languageRoman: "رومن اردو / پښتو", codeSent: "د تایید کوډ ستاسو برېښنالیک ته ولېږل شو.",
    codeResent: "نوی تایید کوډ ستاسو برېښنالیک ته ولېږل شو.",
    imageTab: "انځور / سکرین‌شاټ", videoTab: "ویډیو / ریل",
    imageLabel: "د خبر سکرین‌شاټ یا ټلویزیوني پټه", videoLabel: "ویډیو پورته کړئ یا د ریل لینک ولیکئ",
    imageHelp: "PNG، JPG، WEBP تر 15 MB پورې (OCR + ELA فورنزکس).",
    videoHelp: "MP4/WEBM/MOV پورته کړئ یا د YouTube/TikTok/Facebook لینک ونښلوئ.",
    videoUrlPlaceholder: "https://www.youtube.com/watch?v=... یا TikTok/Reel لینک",
    chooseImage: "انځور وټاکئ", chooseVideo: "ویډیو وټاکئ",
  },
  roman: {
    service: "Multimodal AI engine online", how: "Kaise kaam karta hai", eyebrow: "Har khabar ki tehqeeq",
    headline: "Surkhiyon ke peeche", headlineEnd: "haqeeqat dekhein.", hero: "URL, text, screenshot, aur video clips ka English, Urdu, Pashto aur Roman Urdu mein AI + Live RAG tajziya karein.",
    welcome: "Khush aamdeed", createAccount: "Naya account banayein", verifyTitle: "Email verify karein",
    signInHelp: "Khabar check karne ke liye sign in karein.", registerHelp: "Account banayein aur multimodal verification shuru karein.",
    forgotPassword: "Password bhool gaye?", forgotHelp: "Apna email likhein; reset code bheja jayega.",
    resetPassword: "Password reset karein", resetHelp: "6-hindso ka code aur naya password likhein.",
    sendResetCode: "Reset code bhejein", resendResetCode: "Dobara bhejein",
    newPassword: "Naya password", resetRequestSent: "Agar account mojood hai to email check karein.",
    passwordResetDone: "Password reset ho gaya. Ab sign in karein.",
    showPassword: "Dikhayein", hidePassword: "Chhupayein",
    verifyHelp: "Email par bheja gaya 6-digit code likhein:", email: "Email address", password: "Password",
    mobile: "Mobile (optional)", code: "Verification code", signIn: "Sign in", signUp: "Account banayein",
    verify: "Verify karein", resend: "Dobara code bhejein", needAccount: "Naye user hain? Account banayein",
    haveAccount: "Pehle se account hai? Sign in karein", backToLogin: "Sign in par wapas", signOut: "Sign out",
    chooseLanguage: "Interface language", startAnalysis: "TAJZIYA SHURU KAREIN", analyzerTitle: "Aap kya check karna chahte hain?",
    private: "Mehfooz aur niji", analysisType: "Input mode", articleUrl: "Article URL", pasteText: "Text paste karein",
    articleLink: "ARTICLE LINK", articleText: "KHABAR KA TEXT", urlPlaceholder: "https://news-site.com/article",
    textPlaceholder: "Yahan news ya WhatsApp forward paste karein...", extractText: "Hum khabar ka text khud nikalenge.",
    supportsHttp: "http aur https dono", minChars: "Kam az kam 30 huroof likhein.", maxChars: "Zyada se zyada 50,000 huroof.",
    chars: "huroof", analyze: "Credibility check karein", analyzing: "Multimodal tajziya jari hai…",
    modelNote: "XLM-RoBERTa + Whisper ASR + ELA Forensics + Live Agentic RAG.",
    resultTitle: "AAP KE NATAIJ", clarity: "Wazahat yahan se shuru hoti hai.", resultHelp: "AI score, XAI keywords, forensics aur live RAG citations yahan nazar aayenge.",
    clearVerdict: "Saaf nateeja aur confidence", articleContext: "RAG saboot aur source links",
    inProgress: "TAJZIYA JARI HAI", closer: "Bareeki se jaanch ho rahi hai…", reviewing: "Model aur Live RAG saboot check kar rahe hain.",
    complete: "TAJZIYA MUKAMMAL", credible: "Qabil-e-aitamad lagti hai", misinformation: "Mumkina ghalat khabar",
    needMoreEvidence: "Yaqeeni faislay ke liye kafi saboot nahi",
    realText: "Model ko credible khabar jaise isharay mile.", fakeText: "Model ko ghalat ya sensational khabar jaise isharay mile.",
    unverifiedText: "Model score faislay ki had ke qareeb hai. Nateeja nikalne se pehle azad sources check karein.",
    confidence: "Model score (calibrated nahi)", article: "KHABAR", disclaimer: "AI ke nataij ghalat ho sakte hain; source links zaroor check karein.",
    checkAnother: "Doosri khabar check karein", howHeading: "Asaan istemal, mukammal saboot.",
    howKicker: "MULTIMODAL + MULTILINGUAL FACT CHECK", step1: "URL, Text, Image ya Video dein", step1Text: "Kisi bhi WhatsApp screenshot, TikTok clip ya news link ko upload karein.",
    step2: "OCR, Whisper & ELA Forensics", step2Text: "System text extract karke visual tampering aur audio check karta hai.",
    step3: "Live RAG & XAI Wazahat", step3Text: "BBC, Dawn, Reuters waghera se cross-check karke source links dikhata hai.",
    footer: "Tehqeeq ke baad share karein.", footerMeta: "Multimodal AI Research Platform",
    selectArticleLanguage: "KHABAR KI ZABAN", languageAuto: "Zaban chunein", languageEnglish: "English",
    languageUrdu: "Urdu", languagePashto: "Pashto", languageRoman: "Roman Urdu / Script", codeSent: "Verification code email par bhej diya gaya hai.",
    codeResent: "Naya verification code bhej diya gaya hai.",
    imageTab: "Image / Screenshot", videoTab: "Video / Reel",
    imageLabel: "NEWS SCREENSHOT YA TV TICKER", videoLabel: "VIDEO UPLOAD KAREIN YA REEL URL PASTE KAREIN",
    imageHelp: "PNG, JPG, WEBP (15 MB tak) — Urdu/Pashto/English OCR aur ELA forensics.",
    videoHelp: "MP4/WEBM/MOV upload karein ya YouTube/TikTok/Facebook Reel link dein.",
    videoUrlPlaceholder: "https://www.youtube.com/watch?v=... ya TikTok/Reel link",
    chooseImage: "Screenshot image chunein", chooseVideo: "Video clip chunein",
  },
};

function Icon({ name, size = 20 }) {
  const paths = {
    shield: <><path d="M12 3 20 6v5.5c0 5-3.4 8.1-8 9.5-4.6-1.4-8-4.5-8-9.5V6l8-3Z" /><path d="m9 12 2 2 4-4" /></>,
    link: <><path d="M10 13a5 5 0 0 0 7.1 0l2-2A5 5 0 0 0 12 3.9l-1.1 1.1" /><path d="M14 11a5 5 0 0 0-7.1 0l-2 2A5 5 0 0 0 12 20.1l1.1-1.1" /></>,
    file: <><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8Z" /><path d="M14 2v6h6M8 13h8M8 17h8" /></>,
    image: <><rect x="3" y="4" width="18" height="16" rx="2" /><circle cx="8.5" cy="9.5" r="1.5" /><path d="m21 15-5-5L5 20" /></>,
    video: <><rect x="2" y="5" width="15" height="14" rx="2" /><path d="m17 10 5-3v10l-5-3Z" /></>,
    arrow: <><path d="M5 12h14M13 6l6 6-6 6" /></>,
    spark: <><path d="m12 3 1.9 5.8L20 11l-6.1 2.2L12 19l-1.9-5.8L4 11l6.1-2.2L12 3Z" /><path d="m19 14 1.1 2.1L22 17l-1.9.9L19 20l-1.1-2.1L16 17l1.9-.9L19 14Z" /></>,
    check: <path d="m5 12 4 4L19 6" />,
    alert: <><path d="M10.3 3.9 2.6 17.2A2 2 0 0 0 4.3 20h15.4a2 2 0 0 0 1.7-2.8L13.7 3.9a2 2 0 0 0-3.4 0Z" /><path d="M12 9v4m0 4h.01" /></>,
  };
  return <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">{paths[name]}</svg>;
}

function App() {
  const [language, setLanguage] = useState(() => localStorage.getItem("misinfo-language") || "en");
  const [token, setToken] = useState(() => localStorage.getItem("misinfo-token") || "");
  const [user, setUser] = useState(null);
  const [sessionLoading, setSessionLoading] = useState(Boolean(localStorage.getItem("misinfo-token")));
  const [authMode, setAuthMode] = useState("login");
  const [authEmail, setAuthEmail] = useState("");
  const [authPassword, setAuthPassword] = useState("");
  const [passwordVisible, setPasswordVisible] = useState(false);
  const [mobile, setMobile] = useState("");
  const [code, setCode] = useState("");
  const [authError, setAuthError] = useState("");
  const [authMessage, setAuthMessage] = useState("");
  const [authLoading, setAuthLoading] = useState(false);
  const [mode, setMode] = useState("url");
  const [articleLanguage, setArticleLanguage] = useState("en");
  const [url, setUrl] = useState("");
  const [text, setText] = useState("");
  const [imageFile, setImageFile] = useState(null);
  const [imagePreviewUrl, setImagePreviewUrl] = useState("");
  const [videoFile, setVideoFile] = useState(null);
  const [videoUrl, setVideoUrl] = useState("");
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const [view, setView] = useState("analyzer");
  const t = translations[language] || translations.en;

  useEffect(() => {
    document.documentElement.lang = language === "roman" ? "en" : language;
    document.documentElement.dir = language === "ur" || language === "ps" ? "rtl" : "ltr";
    localStorage.setItem("misinfo-language", language);
  }, [language]);

  useEffect(() => {
    if (!imageFile) {
      setImagePreviewUrl("");
      return;
    }
    const objectUrl = URL.createObjectURL(imageFile);
    setImagePreviewUrl(objectUrl);
    return () => URL.revokeObjectURL(objectUrl);
  }, [imageFile]);

  useEffect(() => {
    if (!token) return;
    apiRequest("auth/me", { token })
      .then(setUser)
      .catch(() => {
        localStorage.removeItem("misinfo-token");
        setToken("");
        setUser(null);
      })
      .finally(() => setSessionLoading(false));
  }, []);

  function saveSession(data) {
    localStorage.setItem("misinfo-token", data.access_token);
    setToken(data.access_token);
    setUser(data.user);
    setAuthMode("login");
    setAuthPassword("");
    setCode("");
    setAuthError("");
    setAuthMessage("");
  }

  async function submitAuth(event) {
    event.preventDefault();
    setAuthError("");
    setAuthMessage("");
    setAuthLoading(true);
    try {
      if (authMode === "verify") {
        const data = await apiRequest("auth/verify", {
          method: "POST",
          body: { email: authEmail, code },
        });
        saveSession(data);
      } else if (authMode === "forgot-password") {
        await apiRequest("auth/forgot-password", {
          method: "POST",
          body: { email: authEmail },
        });
        setAuthMode("reset-password");
        setCode("");
        setAuthPassword("");
        setAuthMessage(t.resetRequestSent);
      } else if (authMode === "reset-password") {
        await apiRequest("auth/reset-password", {
          method: "POST",
          body: { email: authEmail, code, new_password: authPassword },
        });
        setAuthMode("login");
        setCode("");
        setAuthPassword("");
        setAuthMessage(t.passwordResetDone);
      } else if (authMode === "register") {
        await apiRequest("auth/register", {
          method: "POST",
          body: { email: authEmail, password: authPassword, mobile: mobile.trim() || null },
        });
        setAuthMode("verify");
        setAuthPassword("");
        setAuthMessage(t.codeSent);
      } else {
        const data = await apiRequest("auth/login", {
          method: "POST",
          body: { email: authEmail, password: authPassword },
        });
        saveSession(data);
      }
    } catch (requestError) {
      if (requestError.code === "email_not_verified") {
        setAuthMode("verify");
        if (requestError.verificationCodeSent) {
          setAuthMessage(requestError.message);
          return;
        }
      }
      setAuthError(requestError.message);
    } finally {
      setAuthLoading(false);
    }
  }

  async function resendCode() {
    setAuthError("");
    setAuthMessage("");
    setAuthLoading(true);
    try {
      await apiRequest("auth/resend-verification", {
        method: "POST",
        body: { email: authEmail },
      });
      setAuthMessage(t.codeResent);
    } catch (requestError) {
      setAuthError(requestError.message);
    } finally {
      setAuthLoading(false);
    }
  }

  async function resendPasswordResetCode() {
    setAuthError("");
    setAuthMessage("");
    setAuthLoading(true);
    try {
      await apiRequest("auth/forgot-password", {
        method: "POST",
        body: { email: authEmail },
      });
      setAuthMessage(t.resetRequestSent);
    } catch (requestError) {
      setAuthError(requestError.message);
    } finally {
      setAuthLoading(false);
    }
  }

  function signOut() {
    localStorage.removeItem("misinfo-token");
    setToken("");
    setUser(null);
    setView("analyzer");
    setAuthMode("login");
    setAuthEmail("");
    setAuthPassword("");
    setResult(null);
  }

  const activeValue = mode === "url" ? url : text;
  const canAnalyze = mode === "url"
    ? /^https?:\/\/\S+\.\S+/i.test(url.trim())
    : mode === "text"
      ? text.trim().length >= 30
      : mode === "image"
        ? Boolean(imageFile)
        : Boolean(videoFile || /^https?:\/\/\S+\.\S+/i.test(videoUrl.trim()));
  const isReal = result?.verdict === "REAL";
  const isUnverified = result?.verdict === "UNVERIFIED";

  async function analyze(event) {
    event.preventDefault();
    if (!canAnalyze || loading || !token) return;
    setError("");
    setResult(null);
    setLoading(true);
    try {
      let analysisResult;
      if (mode === "image") {
        const formData = new FormData();
        formData.append("file", imageFile);
        formData.append("language", articleLanguage);
        analysisResult = await apiRequest("analyze/image", {
          method: "POST",
          token,
          body: formData,
        });
      } else if (mode === "video") {
        const formData = new FormData();
        if (videoFile) formData.append("file", videoFile);
        if (videoUrl.trim()) formData.append("video_url", videoUrl.trim());
        formData.append("language", articleLanguage);
        analysisResult = await apiRequest("analyze/video", {
          method: "POST",
          token,
          body: formData,
        });
      } else {
        analysisResult = await apiRequest("analyze", {
          method: "POST",
          token,
          body: mode === "url"
            ? { url: activeValue.trim(), language: articleLanguage }
            : { text: activeValue.trim(), language: articleLanguage },
        });
      }
      setResult(analysisResult);
    } catch (requestError) {
      if (requestError.message.toLowerCase().includes("session") || requestError.message.toLowerCase().includes("sign in")) {
        signOut();
        setAuthError(requestError.message);
      } else {
        setError(requestError.message || "We couldn't analyze this article. Please try again.");
      }
    } finally {
      setLoading(false);
    }
  }

  async function exportPdfReport() {
    if (!result?.analysis_id) return;
    try {
      const pdf = await apiRequest("report/pdf", {
        method: "POST",
        token,
        body: { analysis_id: result.analysis_id },
        responseType: "blob",
      });
      downloadBlob(pdf, `misinformation-audit-${result.analysis_id}.pdf`);
    } catch (requestError) {
      setError(requestError.message || "Could not generate the PDF report.");
    }
  }

  function changeMode(nextMode) {
    setMode(nextMode);
    setError("");
    setResult(null);
  }

  const languageSelector = (
    <label className="language-control">
      <span className="visually-hidden">{t.chooseLanguage}</span>
      <select value={language} onChange={(event) => setLanguage(event.target.value)} aria-label={t.chooseLanguage}>
        {languages.map((item) => <option key={item.code} value={item.code}>{item.label}</option>)}
      </select>
    </label>
  );

  return (
    <div className="app-shell">
      <header className="topbar">
        <a className="brand" href="/" aria-label="Misinformation Buster home">
          <span className="brand-mark"><Icon name="shield" size={23} /></span>
          <span className="brand-name">Misinformation <span>Buster</span></span>
        </a>
        <div className="topbar-right">
          {languageSelector}
          {user ? (
            <>
              <button className={`nav-button ${view === "analyzer" ? "active" : ""}`} type="button" onClick={() => setView("analyzer")}>Analyzer</button>
              <button className={`nav-button ${view === "dashboard" ? "active" : ""}`} type="button" onClick={() => setView("dashboard")}>Dashboard</button>
              <ChatAssistant token={token} currentAnalysis={result} language={language} onUnauthorized={signOut} />
              <span className="account-email">{user.email}</span>
              <button className="sign-out-button" type="button" onClick={signOut}>{t.signOut}</button>
            </>
          ) : (
            <a className="about-link" href="#how-it-works">{t.how} <Icon name="arrow" size={15} /></a>
          )}
        </div>
      </header>

      {!sessionLoading && !user && (
        <main className="auth-main">
          <section className="auth-card" aria-labelledby="auth-title">
            <div className="auth-mark"><Icon name={authMode === "verify" ? "check" : "shield"} size={25} /></div>
            <span className="section-kicker">{authMode === "verify" ? t.verifyTitle : "MISINFORMATION BUSTER"}</span>
            <h1 id="auth-title">{authMode === "verify" ? t.verifyTitle : authMode === "register" ? t.createAccount : authMode === "forgot-password" || authMode === "reset-password" ? t.resetPassword : t.welcome}</h1>
            <p className="auth-description">
              {authMode === "verify" ? `${t.verifyHelp} ${authEmail}` : authMode === "register" ? t.registerHelp : authMode === "forgot-password" ? t.forgotHelp : authMode === "reset-password" ? `${t.resetHelp} ${authEmail}` : t.signInHelp}
            </p>
            <form onSubmit={submitAuth}>
              {authMode !== "verify" && (
                <>
                  <label className="auth-label" htmlFor="auth-email">{t.email}</label>
                  <input id="auth-email" type="email" autoComplete="email" required value={authEmail} onChange={(event) => setAuthEmail(event.target.value)} />
                  {(authMode === "login" || authMode === "register" || authMode === "reset-password") && (
                    <>
                      <label className="auth-label" htmlFor="auth-password">{authMode === "reset-password" ? t.newPassword : t.password}</label>
                      <span className="password-input-wrap">
                        <input id="auth-password" type={passwordVisible ? "text" : "password"} autoComplete={authMode === "login" ? "current-password" : "new-password"} minLength={authMode === "register" || authMode === "reset-password" ? 8 : undefined} required value={authPassword} onChange={(event) => setAuthPassword(event.target.value)} />
                        <button
                          className="password-visibility-toggle"
                          type="button"
                          aria-label={passwordVisible ? t.hidePassword : t.showPassword}
                          aria-pressed={passwordVisible}
                          onClick={() => setPasswordVisible((visible) => !visible)}
                        >
                          {passwordVisible ? t.hidePassword : t.showPassword}
                        </button>
                      </span>
                    </>
                  )}
                  {authMode === "register" && (
                    <>
                      <label className="auth-label" htmlFor="auth-mobile">{t.mobile}</label>
                      <input id="auth-mobile" type="tel" autoComplete="tel" value={mobile} onChange={(event) => setMobile(event.target.value)} />
                    </>
                  )}
                </>
              )}
              {(authMode === "verify" || authMode === "reset-password") && (
                <>
                  <label className="auth-label" htmlFor="auth-code">{t.code}</label>
                  <input id="auth-code" type="text" inputMode="numeric" autoComplete="one-time-code" pattern="[0-9]{6}" maxLength={6} required value={code} onChange={(event) => setCode(event.target.value)} />
                </>
              )}
              {authError && <div className="error-message" role="alert"><Icon name="alert" size={17} />{authError}</div>}
              {authMessage && <div className="success-message" role="status">{authMessage}</div>}
              <button className="analyze-button auth-submit" type="submit" disabled={authLoading}>
                {authLoading ? <span className="spinner" /> : authMode === "verify" ? t.verify : authMode === "register" ? t.signUp : authMode === "forgot-password" ? t.sendResetCode : authMode === "reset-password" ? t.resetPassword : t.signIn}
              </button>
            </form>
            {authMode === "verify" ? (
              <div className="auth-links">
                <button type="button" onClick={resendCode} disabled={authLoading}>{t.resend}</button>
                <button type="button" onClick={() => { setAuthMode("login"); setAuthError(""); setAuthMessage(""); }}>{t.backToLogin}</button>
              </div>
            ) : authMode === "forgot-password" ? (
              <button className="auth-switch" type="button" onClick={() => { setAuthMode("login"); setAuthError(""); setAuthMessage(""); setCode(""); setAuthPassword(""); }}>{t.backToLogin}</button>
            ) : authMode === "reset-password" ? (
              <div className="auth-links">
                <button type="button" onClick={resendPasswordResetCode} disabled={authLoading}>{t.resendResetCode}</button>
                <button type="button" onClick={() => { setAuthMode("login"); setAuthError(""); setAuthMessage(""); setCode(""); setAuthPassword(""); }}>{t.backToLogin}</button>
              </div>
            ) : (
              <>
                {authMode === "login" && (
                  <button className="auth-switch" type="button" onClick={() => { setAuthMode("forgot-password"); setAuthError(""); setAuthMessage(""); }}>
                    {t.forgotPassword}
                  </button>
                )}
              <button className="auth-switch" type="button" onClick={() => { setAuthMode(authMode === "login" ? "register" : "login"); setAuthError(""); setAuthMessage(""); }}>
                {authMode === "login" ? t.needAccount : t.haveAccount}
              </button>
              </>
            )}
          </section>
        </main>
      )}

      {sessionLoading && <main className="auth-main"><p className="session-loading">Checking your session…</p></main>}

      {user && view === "dashboard" && <Dashboard token={token} onNewAnalysis={() => setView("analyzer")} onUnauthorized={signOut} />}

      {user && view === "analyzer" && (
        <main>
          <section className="hero">
            <div className="eyebrow"><Icon name="spark" size={15} /> {t.eyebrow}</div>
            <h1>{t.headline}<br className="mobile-break" /> <span>{t.headlineEnd}</span></h1>
            <p className="hero-copy">{t.hero}</p>
          </section>

          <section className="workspace" aria-label={t.analyzerTitle}>
            <div className="analyzer-card">
              <div className="card-heading">
                <div><span className="section-kicker">{t.startAnalysis}</span><h2>{t.analyzerTitle}</h2></div>
                <span className="secure-note"><Icon name="shield" size={15} /> {t.private}</span>
              </div>
              <div className="mode-tabs" role="tablist" aria-label={t.analysisType}>
                <button type="button" className={mode === "url" ? "mode-tab active" : "mode-tab"} onClick={() => changeMode("url")} role="tab" aria-selected={mode === "url"}><Icon name="link" size={16} /> {t.articleUrl}</button>
                <button type="button" className={mode === "text" ? "mode-tab active" : "mode-tab"} onClick={() => changeMode("text")} role="tab" aria-selected={mode === "text"}><Icon name="file" size={16} /> {t.pasteText}</button>
                <button type="button" className={mode === "image" ? "mode-tab active" : "mode-tab"} onClick={() => changeMode("image")} role="tab" aria-selected={mode === "image"}><Icon name="image" size={16} /> {t.imageTab}</button>
                <button type="button" className={mode === "video" ? "mode-tab active" : "mode-tab"} onClick={() => changeMode("video")} role="tab" aria-selected={mode === "video"}><Icon name="video" size={16} /> {t.videoTab}</button>
              </div>
              <form onSubmit={analyze}>
                <label className="input-label" htmlFor={mode === "url" ? "article-url" : mode === "text" ? "article-text" : mode === "image" ? "image-upload" : "video-upload"}>
                  {mode === "url" ? t.articleLink : mode === "text" ? t.articleText : mode === "image" ? t.imageLabel : t.videoLabel}
                </label>
                {mode === "url" ? (
                  <div className="url-field">
                    <Icon name="link" size={18} />
                    <input id="article-url" type="url" inputMode="url" placeholder={t.urlPlaceholder} value={url} onChange={(event) => setUrl(event.target.value)} autoComplete="url" />
                    {url && <button className="clear-button" type="button" onClick={() => setUrl("")} aria-label="Clear URL">×</button>}
                  </div>
                ) : mode === "text" ? (
                  <textarea id="article-text" placeholder={t.textPlaceholder} value={text} onChange={(event) => setText(event.target.value)} rows={5} maxLength={50000} />
                ) : mode === "image" ? (
                  <div className="upload-dropzone">
                    <input
                      id="image-upload"
                      type="file"
                      accept="image/png,image/jpeg,image/webp,image/bmp"
                      onChange={(event) => setImageFile(event.target.files?.[0] || null)}
                    />
                    {imagePreviewUrl && (
                      <div className="upload-preview">
                        <img src={imagePreviewUrl} alt="Uploaded news screenshot preview" />
                        <span>{imageFile?.name}</span>
                      </div>
                    )}
                  </div>
                ) : (
                  <div className="video-input-stack">
                    <div className="upload-dropzone">
                      <input
                        id="video-upload"
                        type="file"
                        accept="video/mp4,video/webm,video/quicktime,video/x-matroska,video/x-msvideo"
                        onChange={(event) => setVideoFile(event.target.files?.[0] || null)}
                      />
                      {videoFile && <p className="upload-filename">Selected clip: <strong>{videoFile.name}</strong></p>}
                    </div>
                    <div className="url-field">
                      <Icon name="video" size={18} />
                      <input id="video-url" type="url" inputMode="url" placeholder={t.videoUrlPlaceholder} value={videoUrl} onChange={(event) => setVideoUrl(event.target.value)} />
                      {videoUrl && <button className="clear-button" type="button" onClick={() => setVideoUrl("")} aria-label="Clear video URL">×</button>}
                    </div>
                  </div>
                )}
                <label className="input-label language-label" htmlFor="article-language">{t.selectArticleLanguage}</label>
                <select id="article-language" className="article-language-select" value={articleLanguage} onChange={(event) => setArticleLanguage(event.target.value)}>
                  <option value="en">{t.languageEnglish}</option>
                  <option value="ur">{t.languageUrdu}</option>
                  <option value="ps">{t.languagePashto}</option>
                  <option value="roman">{t.languageRoman}</option>
                </select>
                <div className="input-hint">
                  {mode === "url" ? <><span>{t.extractText}</span><span>{t.supportsHttp}</span></> : mode === "text" ? <><span>{t.minChars} {t.maxChars}</span><span>{text.trim().length} {t.chars}</span></> : mode === "image" ? <span>{t.imageHelp}</span> : <span>{t.videoHelp}</span>}
                </div>
                {error && <div className="error-message" role="alert"><Icon name="alert" size={17} />{error}</div>}
                <button className="analyze-button" type="submit" disabled={!canAnalyze || loading}>
                  {loading ? <><span className="spinner" /> {t.analyzing}</> : <>{t.analyze} <Icon name="arrow" size={18} /></>}
                </button>
              </form>
              <div className="model-note"><span className="model-dot" /> {t.modelNote}</div>
            </div>

            <aside className={`result-card ${result ? `has-result ${isReal ? "real-result" : isUnverified ? "unverified-result" : "fake-result"}` : ""}`} aria-live="polite">
              {!result && !loading && (
                <div className="empty-result">
                  <div className="empty-illustration"><span className="orbit orbit-one" /><span className="orbit orbit-two" /><span className="empty-icon"><Icon name="shield" size={31} /></span><span className="sparkle sparkle-one">✳</span><span className="sparkle sparkle-two">✦</span></div>
                  <span className="section-kicker">{t.resultTitle}</span><h2>{t.clarity}</h2><p>{t.resultHelp}</p>
                  <div className="result-points"><span><Icon name="check" size={15} /> {t.clearVerdict}</span><span><Icon name="check" size={15} /> {t.articleContext}</span></div>
                </div>
              )}
              {loading && <div className="loading-result"><div className="loading-ring"><Icon name="spark" size={27} /></div><span className="section-kicker">{t.inProgress}</span><h2>{t.closer}</h2><p>{t.reviewing}</p><div className="loading-bars"><span /><span /><span /></div></div>}
              {result && (
                <div className="verdict-result">
                  <div className={`verdict-icon ${isReal ? "positive" : isUnverified ? "neutral" : "negative"}`}><Icon name={isReal ? "check" : "alert"} size={25} /></div>
                  <span className="section-kicker">{t.complete}</span><h2>{isReal ? t.credible : isUnverified ? t.needMoreEvidence : t.misinformation}</h2>
                  <p className="verdict-description">{isReal ? t.realText : isUnverified ? t.unverifiedText : t.fakeText}</p>
                  <div className="confidence-box"><div className="confidence-label"><span>{t.confidence}</span><strong>{Number(result.confidence).toFixed(1)}%</strong></div><div className="confidence-track"><span style={{ width: `${Math.min(100, Math.max(0, Number(result.confidence)))}%` }} /></div></div>
                  <AnalysisBreakdown result={result} language={language} />
                  {result.title && <div className="article-context"><span className="input-label">{t.article}</span><strong>{result.title}</strong>{result.excerpt && <p>{result.excerpt}</p>}</div>}
                  <button className="check-another" type="button" onClick={exportPdfReport}>Export PDF audit report</button>
                  <div className="disclaimer"><Icon name="spark" size={15} /> {t.disclaimer}</div>
                  <button className="check-another" type="button" onClick={() => { setResult(null); setError(""); }}>{t.checkAnother} <Icon name="arrow" size={16} /></button>
                </div>
              )}
            </aside>
          </section>

          <section className="how-section" id="how-it-works">
            <div className="how-heading"><span className="section-kicker">{t.howKicker}</span><h2>{t.howHeading}</h2></div>
            <div className="steps">
              <article className="step-card"><span className="step-number">01</span><div className="step-icon"><Icon name="link" size={19} /></div><h3>{t.step1}</h3><p>{t.step1Text}</p></article>
              <article className="step-card"><span className="step-number">02</span><div className="step-icon"><Icon name="spark" size={19} /></div><h3>{t.step2}</h3><p>{t.step2Text}</p></article>
              <article className="step-card"><span className="step-number">03</span><div className="step-icon"><Icon name="shield" size={19} /></div><h3>{t.step3}</h3><p>{t.step3Text}</p></article>
            </div>
          </section>
        </main>
      )}

      <footer className="footer"><a className="brand footer-brand" href="/"><span className="brand-mark"><Icon name="shield" size={18} /></span><span className="brand-name">Misinformation <span>Buster</span></span></a><p>{t.footer}</p><span className="footer-meta">{t.footerMeta}</span></footer>
    </div>
  );
}

export default App;
