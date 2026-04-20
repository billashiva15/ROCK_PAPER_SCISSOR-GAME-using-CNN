from flask import Flask ,render_template, request
import tensorflow as tf
import numpy as np
from PIL import Image 
import os

app = Flask(__name__)

#load model
model = tf.keras.models.load_model("rps_cnn_model.h5")

# class labels (same order as training)
classes = ['paper','rock','scissors']

#upload folder
UPLOAD_FOLDER = 'static/uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER


#home page 
@app.route('/')
def home():
    return render_template('index.html')


#prediction route
@app.route('/predict',methods=['POST'])
def predict():
    if 'file' not in request.files:
        return "No file uploaded"
    
    file = request.files['file']
    
    #save image
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(filepath)

    # preprocess image
    img = Image.open(filepath).resize((150,150))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    #prediction
    prediction = model.predict(img_array)
    prediction_class = classes[np.argmax(prediction)]

    return render_template('index.html',
                           prediction=prediction_class,
                           image_path=filepath)
if __name__ == '__main__':
    app.run(debug=True)