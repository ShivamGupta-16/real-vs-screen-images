# 📷 Real-vs-Screen Image Classifier

A deep learning-based image classifier that distinguishes between:

* **Real Images**: Photos of actual physical objects or scenes.
* **Screen Images**: Photos taken of digital displays like monitors, phones, or TVs.

Built using TensorFlow and Keras.

---

## 🚀 Features

* 🔍 Detects whether an image is of a real object or a digital screen.
* 📊 Trained with Convolutional Neural Networks (CNN).
* 🧠 Easily extendable with transfer learning (e.g., MobileNetV2).
* 🖼️ CLI support for both training and predictions.

---

## 📁 Dataset Structure

```
real-vs-screen-images/
🔹 dataset/
🔹 real/       # Real object images
🔹 screen/     # Images of digital screens
🔹 model/
🔹 model.h5    # Saved model after training
🔹 main.py         # Main script for training and prediction
```

> Make sure the dataset is balanced and contains sufficient samples (\~100+ per class for basic results).

---

## 🛠️ Setup Instructions

1. **Clone the Repository**

```bash
git clone https://github.com/ShivamGupta-16/real-vs-screen-images.git
cd real-vs-screen-images
```

2. **Install Dependencies**

```bash
pip install -r requirements.txt
```

> Required packages:
>
> * `tensorflow`
> * `numpy`
> * `Pillow`
> * `scikit-learn`

---

## ⚙️ How to Use

### 🏋️ Train the Model

```bash
python main.py --train
```

* Trains the CNN on your dataset.
* Saves the trained model as `model/model.h5`.

### 🧪 Predict an Image

```bash
python main.py --predict path/to/image.jpg
```

* Predicts whether the image is of a **real object** or a **screen**.
* Sample output:

```
Prediction: Screen (95.42%)
```

---

## 🧠 Model Summary

* ✅ 3 Convolutional Layers with ReLU activation
* ✅ MaxPooling and Dropout for regularization
* ✅ Flatten + Dense layers
* ✅ Sigmoid activation for binary classification

> You can improve accuracy with transfer learning (e.g., MobileNetV2).

---

## 🚧 To-Do

* [ ] Improve dataset quality and balance
* [ ] Integrate MobileNetV2 for higher accuracy
* [ ] Convert to web app using Flask or Streamlit
* [ ] Deploy using Vercel or Heroku

---

## 🤝 Contributing

Contributions are welcome!
Feel free to open issues or pull requests to improve this project.

---

## 📜 License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

---

## 🤛️ Author

**Shivam Gupta**
📧 [shivamguptavns01@gmail.com](mailto:shivamguptavns01@gmail.com)
🌐 [GitHub](https://github.com/ShivamGupta-16)

---
