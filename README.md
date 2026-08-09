# 🤖 Face Age Classification System

نظام تصنيف الفئة العمرية من صورة الوجه باستخدام شبكة **CNN** (Convolutional Neural Network)، مبني بـ **TensorFlow/Keras** وواجهة تفاعلية بـ **Gradio**.

يصنّف الموديل أي صورة وجه لواحدة من 3 فئات:

- 🧒 **Young**
- 👤 **Middle**
- 👴 **Old**

## 📸 عرض توضيحي (Demo)

![Demo Screenshot](demo_screenshot.png)

في المثال أعلاه، الموديل حلّل صورة الوجه وطلع بالنتيجة التالية:
- **Young: 60%**
- **Old: 35%**
- **Middle: 5%**

## 🧠 المشروع بيتكون من جزئين

| الملف | الوصف |
|---|---|
| `cnn_age.ipynb` | نوت بوك تدريب الموديل (تجهيز البيانات، بناء الشبكة، التدريب، التقييم) |
| `app.py` | تطبيق Gradio لتشغيل الموديل المُدرَّب والتنبؤ بصور جديدة |

## 🏗️ معمارية الموديل (CNN Architecture)

```
Input (128, 128, 3)
 → Conv2D(32) → MaxPooling2D
 → Conv2D(64) → MaxPooling2D
 → Conv2D(64) → MaxPooling2D
 → Conv2D(128) → MaxPooling2D
 → Conv2D(128) → MaxPooling2D
 → Flatten
 → Dense(128, relu) → BatchNormalization → Dropout(0.2)
 → Dense(3, softmax)
```

- **Optimizer:** Adam
- **Loss:** Categorical Crossentropy
- **Input Size:** 128×128×3
- **Data Augmentation:** rotation, shift, zoom, horizontal flip (لتقليل الـ overfitting)
- **Class Weights:** متوازنة تلقائيًا بسبب عدم تساوي عدد الصور بين الفئات

## 📊 البيانات (Dataset)

تم استخدام [Faces Age Detection Dataset](https://www.kaggle.com/datasets/arashnic/faces-age-detection-dataset) من Kaggle، مقسّمة إلى:
- **Train** 70%
- **Validation** 15%
- **Test** 15%

## ⚙️ طريقة التشغيل

### 1. تجهيز البيئة

```bash
python -m venv venv
source venv/bin/activate      # على ويندوز: venv\Scripts\activate

pip install tensorflow keras gradio opencv-python numpy
```

> لو هتشغّل النوت بوك كمان (`cnn_age.ipynb`) هتحتاج إضافة:
> `pip install pandas matplotlib seaborn scikit-learn kagglehub pillow`

### 2. توفير ملف الموديل

تأكد إن ملف `model.keras` (الناتج من تدريب النوت بوك) موجود في نفس مجلد `app.py`.

### 3. تشغيل التطبيق

```bash
python app.py
```

هيفتح تطبيق Gradio على:
```
http://localhost:7860
```

ارفع صورة وجه واضحة واضغط **Analyze Face** عشان تشوف نسب كل فئة عمرية.

> 💡ملحوظة: كان فيه خطأ صياغي بسيط في `app.py` (قوس ناقص في نداء `submit_btn.click`) تم تصحيحه في النسخة المرفقة هنا.

### 4. إعادة تدريب الموديل (اختياري)

افتح `cnn_age.ipynb` في Jupyter/Colab وشغّل الخلايا بالترتيب — هيقوم بتحميل الداتاست، بناء الموديل، تدريبه، وحفظه تلقائيًا في `model.keras` عن طريق `ModelCheckpoint`.

## 🛠️ التقنيات المستخدمة

`Python` · `TensorFlow / Keras` · `OpenCV` · `Gradio` · `Pandas` · `Scikit-learn`

## ⚠️ إخلاء مسؤولية

هذا النموذج تعليمي/تجريبي، والتنبؤات تقديرية وليست دقيقة بشكل مطلق — الأداء يعتمد على جودة وتنوع بيانات التدريب.
