import tkinter as tk
from tkinter import *
import numpy as np
from PIL import Image, ImageDraw
from tensorflow.keras.models import load_model

try:
    model = load_model('model/emnist_model.keras')
    print("✅ EMNIST Model loaded successfully!")
except:
    print("❌ Error: Could not find 'model/emnist_model.keras'.")
    exit()

LABELS = {
    0: '0', 1: '1', 2: '2', 3: '3', 4: '4', 5: '5', 6: '6', 7: '7', 8: '8', 9: '9',
    10: 'A', 11: 'B', 12: 'C', 13: 'D', 14: 'E', 15: 'F', 16: 'G', 17: 'H', 18: 'I', 19: 'J',
    20: 'K', 21: 'L', 22: 'M', 23: 'N', 24: 'O', 25: 'P', 26: 'Q', 27: 'R', 28: 'S', 29: 'T',
    30: 'U', 31: 'V', 32: 'W', 33: 'X', 34: 'Y', 35: 'Z',
    36: 'a', 37: 'b', 38: 'd', 39: 'e', 40: 'f', 41: 'g', 42: 'h', 43: 'n', 44: 'q', 45: 'r', 46: 't'
}

class CharRecognizerApp:
    def __init__(self, master):
        self.master = master
        self.master.title("Letter & Digit Recognizer ✍️")
        self.master.geometry("400x480")
        self.master.resizable(False, False)

        self.canvas = tk.Canvas(self.master, width=300, height=300, bg="black", cursor="cross")
        self.canvas.pack(pady=20)
        
        self.canvas.bind("<B1-Motion>", self.draw)
        
        self.image = Image.new("L", (300, 300), 0)
        self.draw_ctx = ImageDraw.Draw(self.image)

        btn_frame = Frame(self.master)
        btn_frame.pack()

        self.btn_predict = Button(btn_frame, text="Predict", command=self.predict_char, 
                                  bg="#2196F3", fg="white", font=("Helvetica", 12, "bold"))
        self.btn_predict.pack(side=LEFT, padx=10)

        self.btn_clear = Button(btn_frame, text="Clear", command=self.clear_canvas, 
                                bg="#f44336", fg="white", font=("Helvetica", 12, "bold"))
        self.btn_clear.pack(side=LEFT, padx=10)

        self.lbl_result = Label(self.master, text="Draw a letter or digit...", font=("Helvetica", 16))
        self.lbl_result.pack(pady=20)

    def draw(self, event):
        x, y = event.x, event.y
        r = 12
        self.canvas.create_oval(x-r, y-r, x+r, y+r, fill="white", outline="white")
        self.draw_ctx.ellipse([x-r, y-r, x+r, y+r], fill=255, outline=255)

    def clear_canvas(self):
        self.canvas.delete("all")
        self.image = Image.new("L", (300, 300), 0)
        self.draw_ctx = ImageDraw.Draw(self.image)
        self.lbl_result.config(text="Draw a letter or digit...")

    def predict_char(self):
        img = self.image.resize((28, 28))
        img_array = np.array(img) / 255.0
        img_array = img_array.reshape(1, 28, 28, 1)
        
        prediction = model.predict(img_array)
        class_idx = np.argmax(prediction)
        confidence = np.max(prediction) * 100
        
        char_label = LABELS.get(class_idx, "?")
        self.lbl_result.config(text=f"Prediction: {char_label} ({confidence:.1f}%)")

if __name__ == "__main__":
    root = tk.Tk()
    app = CharRecognizerApp(root)
    root.mainloop()