# ملخص منظومة الأتمتة وتدفق البيانات — فود وايز مصر

> [!NOTE]
> جميع المواعيد التالية مكتوبة بتوقيت **UTC** وبما يقابلها بتوقيت **القاهرة الشتوي (`UTC+2`)**. كل العمليات مصممة بنظام **التخزين التراكمي (Upsert / Append)** دون حذف أي بيانات تاريخية.

---

## المخطط العام لتدفق البيانات (End-to-End Flow)

```mermaid
flowchart TD
    A["مصادر البيانات الحية<br/>سعر الدولار (open.er-api) + طقس 4 مناطق (Open-Meteo)"] -->|"يومياً 10:00 مساءً بتوقيت القاهرة"| B["التجميع اليومي<br/>scripts/collect_daily_live.py"]
    B -->|"دمج تراكمي بدون حذف (Upsert)"| C["بيانات حية يومية<br/>data/live/daily_usd.csv + daily_weather_4regions.csv"]
    C -->|"يوم 1 من كل شهر 4:00 فجراً بتوقيت القاهرة"| D["المعالجة الشهرية<br/>scripts/run_monthly_pipeline.py"]
    D -->|"إضافة الشهر الجديد على السلسلة من 2015"| E["البيانات الموحدة<br/>data/processed/master_food_dataset.csv"]
    E -->|"LightGBM + SHAP + Risk Scoring"| F["ملفات التوقعات والمخاطر<br/>models/latest_forecast.csv + risk_summary.csv + alerts.csv"]
    F -->|"Push تلقائي لفرع main"| G["منصة فود وايز مصر (Streamlit Cloud)<br/>تحديث تلقائي لكل الصفحات الـ 7 والمساعد الذكي"]
    H["فحص الاستيقاظ كل 6 ساعات<br/>.github/workflows/wake_up.yml"] -->|"Playwright Chromium"| G
```

---

## جدول مواعيد GitHub Actions

| المهمة (Workflow) | التعبير الزمني (Cron) | التوقيت العالمي (UTC) | بتوقيت القاهرة (`UTC+2`) | ماذا تفعل بالضبط؟ |
| :--- | :--- | :--- | :--- | :--- |
| **التجميع اليومي للبيانات الحية**<br/>[daily_live_collect.yml](file:///e:/DEPI/Capstone/FoodWise-Egypt/.github/workflows/daily_live_collect.yml) | `0 20 * * *` | يومياً `20:00` | يومياً `10:00 مساءً` | يجلب سعر الدولار اليومي وطقس الـ 4 مناطق (مع تغطية آخر 14 يوماً احتياطياً) ويحفظهم في `data/live/` ثم يرفع التحديث إلى `main`. |
| **إغلاق الشهر وبناء التوقعات**<br/>[monthly_pipeline.yml](file:///e:/DEPI/Capstone/FoodWise-Egypt/.github/workflows/monthly_pipeline.yml) | `0 2 1 * *` | يوم 1 بالشهر `02:00` | يوم 1 بالشهر `4:00 فجراً` | يجمّع الشهر المنتهي من `data/live/`، يضيفه إلى `data/processed/`، ينشئ توقعات ومخاطر الشهر الجديد في `models/`، ويرفعهم تلقائياً. |
| **إبقاء التطبيق نشطاً**<br/>[wake_up.yml](file:///e:/DEPI/Capstone/FoodWise-Egypt/.github/workflows/wake_up.yml) | `0 */6 * * *` | `00:00`, `06:00`, `12:00`, `18:00` | `2:00 ص`, `8:00 ص`, `2:00 م`, `8:00 م` | يفتح رابط التطبيق عبر Chromium، وإذا كان التطبيق نائماً يضغط تلقائياً على زر إعادة التشغيل. |

---

## ماذا يحدث للبيانات عند انتقال الشهر؟ (مثال: نهاية ديسمبر وبداية يناير)

1. **البيانات اليومية (`data/live/`):**
   - سكريبت [collect_daily_live.py](file:///e:/DEPI/Capstone/FoodWise-Egypt/scripts/collect_daily_live.py) و[live_api.py](file:///e:/DEPI/Capstone/FoodWise-Egypt/src/live_api.py) يعتمدان على الدمج بالمفتاح (`date` للدولار، و`time + region` للطقس).
   - أيام شهر ديسمبر تظل محفوظة بالكامل داخل `daily_usd.csv` و`daily_weather_4regions.csv`، وتُضاف فوقها أيام شهر يناير الجديدة دون أي مسح.

2. **البيانات الشهرية (`data/processed/`):**
   - يوم **1 يناير الساعة 4:00 فجراً**، يلتقط [monthly_pipeline.yml](file:///e:/DEPI/Capstone/FoodWise-Egypt/.github/workflows/monthly_pipeline.yml) تلقائياً أن الشهر المنتهي هو `2026-12`.
   - ينفذ أولاً `--lookback-days 35` لضمان عدم نقص أي يوم طقس في نهاية ديسمبر.
   - يحسب مؤشرات الدولار الشهرية (المتوسط، الإغلاق، التذبذب، والتغير الشهري) ومؤشرات الطقس للـ 4 مناطق (القاهرة الكبرى، البحيرة، الشرقية، المنيا).
   - يضيف الـ 57 صفاً لشهر `2026-12` داخل [master_food_dataset.csv](file:///e:/DEPI/Capstone/FoodWise-Egypt/data/processed/master_food_dataset.csv) و[weather_regions_monthly.csv](file:///e:/DEPI/Capstone/FoodWise-Egypt/data/processed/weather_regions_monthly.csv) مع بقاء السلسلة كاملة من `2015-01`.

3. **التوقعات والمخاطر (`models/`):**
   - يشغّل [pipeline_update.py](file:///e:/DEPI/Capstone/FoodWise-Egypt/src/pipeline_update.py) نموذج LightGBM ومكوّن المخاطر [train_risk.py](file:///e:/DEPI/Capstone/FoodWise-Egypt/src/train_risk.py) لتوليد توقعات **يناير 2027** في `latest_forecast.csv` و`risk_summary.csv` و`alerts.csv` و`risk_config.json`.

---

## تحديث الواجهة وإعادة التدريب (Retraining)

- **ديناميكية الصفحات الـ 7 والمساعد الذكي:**
  - جميع الأرقام، عدد الشهور (`143` ← `144`)، أحدث شهر (`نوفمبر` ← `ديسمبر`)، وشهر التوقع (`ديسمبر` ← `يناير 2027`) تُقرأ ديناميكياً من الملفات المحدّثة في `data/processed/` و`models/`.
  - الكاش في [utils.py](file:///e:/DEPI/Capstone/FoodWise-Egypt/app/utils.py) و[7_AI_Assistant.py](file:///e:/DEPI/Capstone/FoodWise-Egypt/app/pages/7_AI_Assistant.py) مضبوط بمدة `ttl=600` (10 دقائق)، كما أن المساعد الذكي في [chatbot.py](file:///e:/DEPI/Capstone/FoodWise-Egypt/src/chatbot.py) يحدّث التغطية الزمنية تلقائياً حسب أحدث شهر متاح.
- **ملاحظة مهمة عند إعادة التدريب مستقبلاً:**
  - بيانات الدولار والطقس اليومية والشهرية هي **مشاهدات فعلية حقيقية 100%**.
  - أسعار السلع والتضخم بعد يونيو 2026 تُستكمل مؤقتاً بتوقعات الموديل المتسلسلة (لعدم وجود API عام لـ CAPMAS)؛ لذلك عند إصدار بيانات CAPMAS الرسمية مستقبلاً، مرّرها عبر `--prices-csv` و`--headline-inf` في [run_monthly_pipeline.py](file:///e:/DEPI/Capstone/FoodWise-Egypt/scripts/run_monthly_pipeline.py) لاستبدال القيم المقدّرة بالأسعار الفعلية **قبل إعادة التدريب**.
