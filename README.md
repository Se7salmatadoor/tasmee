# تسميع — Tasmee

مراجعة حفظ القرآن بصوتك، على الجهاز نفسه، من غير إنترنت بعد أول تحميل.
Review your Quran memorisation by voice. Everything runs on the device; no server, no account, no audio leaves the phone.

## إيه اللي بيعمله
- بتختار سورة، بتضغط المايك، وبتقرأ الآية.
- التطبيق بيحوّل كلامك لنص على الجهاز، ويقارنه بكلمات الآية.
- كل كلمة بتتعلّم: صح (أخضر)، قريبة (أصفر)، غلط (أحمر)، أو ناقصة (مشطوبة).
- زرار «إخفاء الآية» تقرأ من حفظك، والتقدم بيتحفظ على الجهاز.

## اللي مش بيعمله
- **مش بيحكم على التجويد ولا المخارج ولا المدود.** ده شغل شيخ مجاز، مش تطبيق.
- مش دقيق مع الصوت الهادي جدًا أو الضوضاء العالية أو التلاوة السريعة غير المعتادة.
- مش بديل عن السماع من شيخ.

## إزاي بيشتغل
- التعرف الصوتي: [Tarteel AI](https://huggingface.co/tarteel-ai) Whisper model مضبوط على تلاوة القرآن (Apache-2.0)، متحوّل ONNX int8 (~41 ميجا) عن طريق [emadjumaah/mishkat-whisper-tiny-ar-quran-onnx](https://huggingface.co/emadjumaah/mishkat-whisper-tiny-ar-quran-onnx).
- التشغيل في المتصفح: [transformers.js](https://github.com/huggingface/transformers.js) + WebAssembly.
- نص القرآن: [Quran.com API](https://api.quran.com). التلاوة المرجعية: مشاري العفاسي (verses.quran.com).
- مفيش أي بيانات بتطلع من الجهاز. مفيش تتبع، مفيش إعلانات.

## التشغيل محليًا
```bash
python3 -m http.server 8000
# افتح http://localhost:8000
```
لازم https أو localhost علشان المايك يشتغل.

## الترخيص
الكود في المشروع ده للاستخدام الشخصي والمجتمعي. الموديل بترخيص Apache-2.0 من Tarteel AI.
