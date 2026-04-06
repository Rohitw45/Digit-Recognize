from flask import Flask,render_template,request
from tensorflow import keras
import numpy
from PIL import Image
import base64
from io import BytesIO


app = Flask(__name__)

model = keras.models.load_model("./1model.keras")

@app.get("/")
def homePage():
    return render_template("index.html")
@app.post("/upload")
def postImage():
    image = request.get_json().get("image").split(",")[1]
    image = Image.open(BytesIO(base64.b64decode(image)))
    image = image.convert("L")
    image = image.resize((28,28))
    image.save("./uploads/image.png")
    imageArr = numpy.array(image)
    imageArr = imageArr.reshape((1,28,28,1))
    prediction = model.predict(imageArr)
    number = str(numpy.argmax(prediction))

    return {"result": number}

if __name__ == "__main__":
    app.run()


