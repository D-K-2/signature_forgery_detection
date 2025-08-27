from flask import Flask, render_template, flash, request, redirect, url_for
from werkzeug.utils import secure_filename
import os
import ocr
import lineSweep
import svm

app = Flask(__name__)
UPLOAD_FOLDER = 'static/uploads'
app.config['SECRET_KEY'] = 'asldfkjlj'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/reload')
def reload_page():
    dir1 = 'static/uploads'
    dir2 = 'static/OCR_Results'
    dir3 = 'static/LineSweep_Results'
    for f in os.listdir(dir1):
        os.remove(os.path.join(dir1, f))
    for f in os.listdir(dir2):
        os.remove(os.path.join(dir2, f))
    for f in os.listdir(dir3):
        os.remove(os.path.join(dir3, f))
    return redirect('/')

@app.route('/predict', methods=['POST'])
def upload_image():
    if 'file' not in request.files:
        flash('No file part')
        return redirect(request.url)

    file = request.files['file']
    if file.filename == '':
        flash('No image selected for uploading')
        return redirect(request.url)

    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        # Clear uploads folder
        for f in os.listdir(app.config['UPLOAD_FOLDER']):
            os.remove(os.path.join(app.config['UPLOAD_FOLDER'], f))
        file.save(os.path.join(app.config['UPLOAD_FOLDER'], filename))
        
        # Now, process the image immediately after upload
        ocr_filename = ocr.ocr_algo(filename)
        linesweep_filename = lineSweep.lineSweep_algo(ocr_filename)

        # Get prediction from SVM
        prediction_result = svm.svm_algo(linesweep_filename)
        
        ret = "Genuine Signature" if prediction_result == "Genuine" else "Forged Signature"
        return render_template("home.html", result=ret)
    else:
        flash('Allowed image types are - png, jpg, jpeg, gif')
        return redirect(request.url)

if __name__ == '__main__':
    app.run(debug=True)