## Why do we need Mask Detection?
In these uncertain times, human civilization needs to quickly adapt to the threat at hand. While wearing mask is not the ultimate solution, it still reduces the rate of transmission of the virus. For us, to create such safe ecosystem, we need techniques like Mask Detection to ensure that the rate of transmission is controlled in highly crowded public spaces and other areas where risk of transmission is high.

In this notebook, following process is adopted:
* Step1: Extract the face data for training.
* Step2: Train the classifier to classify faces into mask or non-mask labels.
* Step3: Detect Faces in testing data using SSD Face Detector.
* Step4: By using the trained classifier, classify the detected faces.

## Content
1.[Importing Libraries and Directories](#section-one)
2.[What is SSD?](#section-two)
3.[Functions](#section-three) 
4.[Data Preprocessing](#section-four)
5.[Model Architecture and Training Process](#section-five)
6.[Training and Validation Visualizations](#section-six)
7.[Model Testing](#section-seven)
8.[Conclusion](#section-eight)

<a id="section-one"></a>
## Importing Libraries and Directories


```python
import pandas as pd
import numpy as np
import cv2
import json
import os
import matplotlib.pyplot as plt
import random
import seaborn as sns
from keras.models import Sequential
from keras import optimizers
from keras import backend as K
from keras.layers import Dense, Dropout, Activation, Flatten
from keras.layers import Conv2D, MaxPooling2D, BatchNormalization
from sklearn.model_selection import train_test_split
from keras.preprocessing.image import ImageDataGenerator
directory = "../input/face-mask-detection-dataset/Medical mask/Medical mask/Medical Mask/annotations"
image_directory = "../input/face-mask-detection-dataset/Medical mask/Medical mask/Medical Mask/images"
df = pd.read_csv("../input/face-mask-detection-dataset/train.csv")
df_test = pd.read_csv("../input/face-mask-detection-dataset/submission.csv")
```

    Using TensorFlow backend.
    

<a id="section-two"></a>
## What is SSD?
SSD is **Single Shot Multibox Detector**. It is a technique that is used to detect objects in images using a single deep neural network. Basically its used for object detection in an image. By using a **base architecture of VGG-16 Architecture**, SSD is able to out perform other object detectors like YOLO and Faster R-CNN in both speed and accuracy. The architecture of SSD is given in the figure below. Training a SSD model from scratch will require a lot of data, so here I have imported pretrained weights **(Caffe Face Detector Model)** using OpenCV.

![SSD Architecture](https://www.researchgate.net/profile/Adam_Nowosielski/publication/332948824/figure/fig5/AS:767146284036100@1559913335810/The-model-of-Single-Shot-MultiBox-Detector-SSD-25.ppm)


```python
cvNet = cv2.dnn.readNetFromCaffe('../input/caffe-face-detector-opencv-pretrained-model/architecture.txt','../input/caffe-face-detector-opencv-pretrained-model/weights.caffemodel')
```

<a id="section-three"></a>
## Functions 
1. JSON Function fetches the json file that has the data of bounding box in the training dataset.
2. Gamma correction, or often simply gamma, is a nonlinear operation used to encode and decode luminance or tristimulus values in video or still image systems. In simple terms it is used to instill some light in the image. If gamma < 1, image will shift towards darker end of the spectrum and when gamma > 1, there will be more light in the image.


```python
def getJSON(filePathandName):
    with open(filePathandName,'r') as f:
        return json.load(f)
```


```python
def adjust_gamma(image, gamma=1.0):
    invGamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** invGamma) * 255 for i in np.arange(0, 256)])
    return cv2.LUT(image.astype(np.uint8), table.astype(np.uint8))
```

<a id="section-four"></a>
## Data Preprocessing 

Lets look at the JSON data given for training:
* The Annotations field contains the data of all the faces present in a particular image.
* There are various classnames but the true classnames are **face_with_mask** and **face_no_mask**.


```python
jsonfiles= []
for i in os.listdir(directory):
    jsonfiles.append(getJSON(os.path.join(directory,i)))
jsonfiles[0]
```




    {'FileName': '3758.png',
     'NumOfAnno': 2,
     'Annotations': [{'isProtected': False,
       'ID': 217843115901993120,
       'BoundingBox': [112, 4, 455, 441],
       'classname': 'face_with_mask',
       'Confidence': 1,
       'Attributes': {}},
      {'isProtected': False,
       'ID': 12530598208497002,
       'BoundingBox': [113, 237, 345, 440],
       'classname': 'mask_colorful',
       'Confidence': 1,
       'Attributes': {}}]}




```python
df = pd.read_csv("../input/face-mask-detection-dataset/train.csv")
df.head()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>name</th>
      <th>x1</th>
      <th>x2</th>
      <th>y1</th>
      <th>y2</th>
      <th>classname</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>2756.png</td>
      <td>69</td>
      <td>126</td>
      <td>294</td>
      <td>392</td>
      <td>face_with_mask</td>
    </tr>
    <tr>
      <th>1</th>
      <td>2756.png</td>
      <td>505</td>
      <td>10</td>
      <td>723</td>
      <td>283</td>
      <td>face_with_mask</td>
    </tr>
    <tr>
      <th>2</th>
      <td>2756.png</td>
      <td>75</td>
      <td>252</td>
      <td>264</td>
      <td>390</td>
      <td>mask_colorful</td>
    </tr>
    <tr>
      <th>3</th>
      <td>2756.png</td>
      <td>521</td>
      <td>136</td>
      <td>711</td>
      <td>277</td>
      <td>mask_colorful</td>
    </tr>
    <tr>
      <th>4</th>
      <td>6098.jpg</td>
      <td>360</td>
      <td>85</td>
      <td>728</td>
      <td>653</td>
      <td>face_no_mask</td>
    </tr>
  </tbody>
</table>
</div>



* By using the mask label and non_mask label, the bounding box data from json files is extracted.
* The faces from any particular image are extracted and stored in the data list along with its label for the training process.


```python
data = []
img_size = 124
mask = ['face_with_mask']
non_mask = ["face_no_mask"]
labels={'mask':0,'without mask':1}
for i in df["name"].unique():
    f = i+".json"
    for j in getJSON(os.path.join(directory,f)).get("Annotations"):
        if j["classname"] in mask:
            x,y,w,h = j["BoundingBox"]
            img = cv2.imread(os.path.join(image_directory,i),1)
            img = img[y:h,x:w]
            img = cv2.resize(img,(img_size,img_size))
            data.append([img,labels["mask"]])
        if j["classname"] in non_mask:
            x,y,w,h = j["BoundingBox"]
            img = cv2.imread(os.path.join(image_directory,i),1)
            img = img[y:h,x:w]
            img = cv2.resize(img,(img_size,img_size))    
            data.append([img,labels["without mask"]])
random.shuffle(data)    
```


```python
len(data)
```




    5749



* The visualization below tells us that the **Number of Mask images > Number of Non-Mask images**, so this is an imbalanced dataset. But since we are using a SSD pretrained model, which is trained to detect non-mask faces, this imbalance would not matter a lot.


```python
p = []
for face in data:
    if(face[1] == 0):
        p.append("Mask")
    else:
        p.append("No Mask")
sns.countplot(p)
```




    <matplotlib.axes._subplots.AxesSubplot at 0x7f1b0eb8c6d0>




    
![png](output_17_1.png)
    



```python
X = []
Y = []
for features,label in data:
    X.append(features)
    Y.append(label)

```


```python
X[0].shape
```




    (124, 124, 3)




```python
X = np.array(X)/255.0
X = X.reshape(-1,124,124,3)
Y = np.array(Y)
```


```python
np.unique(Y)
```




    array([0, 1])




```python
Y.shape
```




    (5749,)



<a id="section-five"></a>
## Model Architecture and Training Process 


```python
model = Sequential()

model.add(Conv2D(32, (3, 3), padding = "same", activation='relu', input_shape=(124,124,3)))
model.add(Conv2D(64, (3, 3), activation='relu'))
model.add(Conv2D(128, (3, 3), activation='relu'))
model.add(MaxPooling2D(pool_size=(2,2)))
model.add(Dropout(0.25))
 
model.add(Flatten())
model.add(Dropout(0.5))
model.add(Dense(50, activation='relu'))
model.add(Dropout(0.5))
model.add(Dense(1, activation='sigmoid'))
```


```python
model.summary()
```

    Model: "sequential_1"
    _________________________________________________________________
    Layer (type)                 Output Shape              Param #   
    =================================================================
    conv2d_1 (Conv2D)            (None, 124, 124, 32)      896       
    _________________________________________________________________
    conv2d_2 (Conv2D)            (None, 122, 122, 64)      18496     
    _________________________________________________________________
    conv2d_3 (Conv2D)            (None, 120, 120, 128)     73856     
    _________________________________________________________________
    max_pooling2d_1 (MaxPooling2 (None, 60, 60, 128)       0         
    _________________________________________________________________
    dropout_1 (Dropout)          (None, 60, 60, 128)       0         
    _________________________________________________________________
    flatten_1 (Flatten)          (None, 460800)            0         
    _________________________________________________________________
    dropout_2 (Dropout)          (None, 460800)            0         
    _________________________________________________________________
    dense_1 (Dense)              (None, 50)                23040050  
    _________________________________________________________________
    dropout_3 (Dropout)          (None, 50)                0         
    _________________________________________________________________
    dense_2 (Dense)              (None, 1)                 51        
    =================================================================
    Total params: 23,133,349
    Trainable params: 23,133,349
    Non-trainable params: 0
    _________________________________________________________________
    


```python
model.compile(loss='binary_crossentropy', optimizer='adam' ,metrics=['accuracy'])
```


```python
xtrain,xval,ytrain,yval=train_test_split(X, Y,train_size=0.8,random_state=0)
```


```python
datagen = ImageDataGenerator(
        featurewise_center=False,  
        samplewise_center=False,  
        featurewise_std_normalization=False,  
        samplewise_std_normalization=False,  
        zca_whitening=False,    
        rotation_range=15,    
        width_shift_range=0.1,
        height_shift_range=0.1,  
        horizontal_flip=True,  
        vertical_flip=False)
datagen.fit(xtrain)
```


```python
history = model.fit_generator(datagen.flow(xtrain, ytrain, batch_size=32),
                    steps_per_epoch=xtrain.shape[0]//32,
                    epochs=50,
                    verbose=1,
                    validation_data=(xval, yval))
```

    Epoch 1/50
    143/143 [==============================] - 24s 165ms/step - loss: 0.4193 - accuracy: 0.8235 - val_loss: 0.2840 - val_accuracy: 0.8774
    Epoch 2/50
    143/143 [==============================] - 20s 138ms/step - loss: 0.2781 - accuracy: 0.8881 - val_loss: 0.2378 - val_accuracy: 0.9000
    Epoch 3/50
    143/143 [==============================] - 21s 144ms/step - loss: 0.2622 - accuracy: 0.8984 - val_loss: 0.2378 - val_accuracy: 0.9009
    Epoch 4/50
    143/143 [==============================] - 19s 131ms/step - loss: 0.2466 - accuracy: 0.9056 - val_loss: 0.2647 - val_accuracy: 0.8887
    Epoch 5/50
    143/143 [==============================] - 19s 136ms/step - loss: 0.2510 - accuracy: 0.8995 - val_loss: 0.2259 - val_accuracy: 0.9122
    Epoch 6/50
    143/143 [==============================] - 20s 143ms/step - loss: 0.2363 - accuracy: 0.9046 - val_loss: 0.2068 - val_accuracy: 0.9209
    Epoch 7/50
    143/143 [==============================] - 19s 131ms/step - loss: 0.2254 - accuracy: 0.9069 - val_loss: 0.1927 - val_accuracy: 0.9226
    Epoch 8/50
    143/143 [==============================] - 19s 131ms/step - loss: 0.2325 - accuracy: 0.9126 - val_loss: 0.1887 - val_accuracy: 0.9287
    Epoch 9/50
    143/143 [==============================] - 19s 135ms/step - loss: 0.2246 - accuracy: 0.9078 - val_loss: 0.2035 - val_accuracy: 0.9148
    Epoch 10/50
    143/143 [==============================] - 19s 134ms/step - loss: 0.2062 - accuracy: 0.9181 - val_loss: 0.1950 - val_accuracy: 0.9252
    Epoch 11/50
    143/143 [==============================] - 19s 135ms/step - loss: 0.2254 - accuracy: 0.9098 - val_loss: 0.1953 - val_accuracy: 0.9296
    Epoch 12/50
    143/143 [==============================] - 19s 132ms/step - loss: 0.2176 - accuracy: 0.9157 - val_loss: 0.1751 - val_accuracy: 0.9313
    Epoch 13/50
    143/143 [==============================] - 19s 136ms/step - loss: 0.2117 - accuracy: 0.9210 - val_loss: 0.2099 - val_accuracy: 0.9191
    Epoch 14/50
    143/143 [==============================] - 18s 128ms/step - loss: 0.2303 - accuracy: 0.9131 - val_loss: 0.1858 - val_accuracy: 0.9261
    Epoch 15/50
    143/143 [==============================] - 19s 136ms/step - loss: 0.2053 - accuracy: 0.9225 - val_loss: 0.2028 - val_accuracy: 0.9261
    Epoch 16/50
    143/143 [==============================] - 19s 133ms/step - loss: 0.2118 - accuracy: 0.9192 - val_loss: 0.1740 - val_accuracy: 0.9357
    Epoch 17/50
    143/143 [==============================] - 18s 129ms/step - loss: 0.2131 - accuracy: 0.9188 - val_loss: 0.1685 - val_accuracy: 0.9339
    Epoch 18/50
    143/143 [==============================] - 19s 132ms/step - loss: 0.2008 - accuracy: 0.9245 - val_loss: 0.1724 - val_accuracy: 0.9330
    Epoch 19/50
    143/143 [==============================] - 19s 133ms/step - loss: 0.2047 - accuracy: 0.9273 - val_loss: 0.1828 - val_accuracy: 0.9322
    Epoch 20/50
    143/143 [==============================] - 19s 131ms/step - loss: 0.2035 - accuracy: 0.9229 - val_loss: 0.1772 - val_accuracy: 0.9383
    Epoch 21/50
    143/143 [==============================] - 18s 128ms/step - loss: 0.1834 - accuracy: 0.9338 - val_loss: 0.1678 - val_accuracy: 0.9400
    Epoch 22/50
    143/143 [==============================] - 19s 136ms/step - loss: 0.1928 - accuracy: 0.9337 - val_loss: 0.1526 - val_accuracy: 0.9435
    Epoch 23/50
    143/143 [==============================] - 19s 131ms/step - loss: 0.1820 - accuracy: 0.9262 - val_loss: 0.1515 - val_accuracy: 0.9409
    Epoch 24/50
    143/143 [==============================] - 19s 131ms/step - loss: 0.1832 - accuracy: 0.9262 - val_loss: 0.1599 - val_accuracy: 0.9443
    Epoch 25/50
    143/143 [==============================] - 20s 139ms/step - loss: 0.1906 - accuracy: 0.9280 - val_loss: 0.1711 - val_accuracy: 0.9278
    Epoch 26/50
    143/143 [==============================] - 18s 127ms/step - loss: 0.1986 - accuracy: 0.9245 - val_loss: 0.1499 - val_accuracy: 0.9452
    Epoch 27/50
    143/143 [==============================] - 19s 133ms/step - loss: 0.1792 - accuracy: 0.9308 - val_loss: 0.1892 - val_accuracy: 0.9261
    Epoch 28/50
    143/143 [==============================] - 20s 143ms/step - loss: 0.1935 - accuracy: 0.9249 - val_loss: 0.1983 - val_accuracy: 0.9270
    Epoch 29/50
    143/143 [==============================] - 19s 130ms/step - loss: 0.1874 - accuracy: 0.9256 - val_loss: 0.1476 - val_accuracy: 0.9470
    Epoch 30/50
    143/143 [==============================] - 19s 133ms/step - loss: 0.1818 - accuracy: 0.9330 - val_loss: 0.1586 - val_accuracy: 0.9391
    Epoch 31/50
    143/143 [==============================] - 19s 134ms/step - loss: 0.1900 - accuracy: 0.9304 - val_loss: 0.1420 - val_accuracy: 0.9496
    Epoch 32/50
    143/143 [==============================] - 19s 134ms/step - loss: 0.1751 - accuracy: 0.9328 - val_loss: 0.1550 - val_accuracy: 0.9435
    Epoch 33/50
    143/143 [==============================] - 19s 132ms/step - loss: 0.1674 - accuracy: 0.9373 - val_loss: 0.1404 - val_accuracy: 0.9461
    Epoch 34/50
    143/143 [==============================] - 18s 128ms/step - loss: 0.1797 - accuracy: 0.9284 - val_loss: 0.1657 - val_accuracy: 0.9383
    Epoch 35/50
    143/143 [==============================] - 20s 137ms/step - loss: 0.1849 - accuracy: 0.9321 - val_loss: 0.1621 - val_accuracy: 0.9400
    Epoch 36/50
    143/143 [==============================] - 18s 129ms/step - loss: 0.1844 - accuracy: 0.9294 - val_loss: 0.1467 - val_accuracy: 0.9470
    Epoch 37/50
    143/143 [==============================] - 19s 130ms/step - loss: 0.1686 - accuracy: 0.9358 - val_loss: 0.1528 - val_accuracy: 0.9443
    Epoch 38/50
    143/143 [==============================] - 20s 138ms/step - loss: 0.1680 - accuracy: 0.9378 - val_loss: 0.1641 - val_accuracy: 0.9304
    Epoch 39/50
    143/143 [==============================] - 18s 129ms/step - loss: 0.1685 - accuracy: 0.9409 - val_loss: 0.1609 - val_accuracy: 0.9391
    Epoch 40/50
    143/143 [==============================] - 19s 133ms/step - loss: 0.1672 - accuracy: 0.9328 - val_loss: 0.1401 - val_accuracy: 0.9470
    Epoch 41/50
    143/143 [==============================] - 19s 134ms/step - loss: 0.1659 - accuracy: 0.9369 - val_loss: 0.1431 - val_accuracy: 0.9443
    Epoch 42/50
    143/143 [==============================] - 19s 132ms/step - loss: 0.1775 - accuracy: 0.9339 - val_loss: 0.1409 - val_accuracy: 0.9478
    Epoch 43/50
    143/143 [==============================] - 18s 128ms/step - loss: 0.1715 - accuracy: 0.9347 - val_loss: 0.1475 - val_accuracy: 0.9400
    Epoch 44/50
    143/143 [==============================] - 20s 139ms/step - loss: 0.1732 - accuracy: 0.9355 - val_loss: 0.1419 - val_accuracy: 0.9461
    Epoch 45/50
    143/143 [==============================] - 19s 131ms/step - loss: 0.1780 - accuracy: 0.9275 - val_loss: 0.1371 - val_accuracy: 0.9504
    Epoch 46/50
    143/143 [==============================] - 19s 129ms/step - loss: 0.1587 - accuracy: 0.9411 - val_loss: 0.1453 - val_accuracy: 0.9452
    Epoch 47/50
    143/143 [==============================] - 20s 139ms/step - loss: 0.1859 - accuracy: 0.9290 - val_loss: 0.1319 - val_accuracy: 0.9513
    Epoch 48/50
    143/143 [==============================] - 18s 127ms/step - loss: 0.1641 - accuracy: 0.9399 - val_loss: 0.1363 - val_accuracy: 0.9504
    Epoch 49/50
    143/143 [==============================] - 19s 133ms/step - loss: 0.1697 - accuracy: 0.9347 - val_loss: 0.1481 - val_accuracy: 0.9470
    Epoch 50/50
    143/143 [==============================] - 19s 133ms/step - loss: 0.1723 - accuracy: 0.9379 - val_loss: 0.1322 - val_accuracy: 0.9504
    

<a id="section-six"></a>
## Training and Validation Visualizations


```python
plt.plot(history.history['accuracy'],'g')
plt.plot(history.history['val_accuracy'],'b')
plt.title('Training Accuracy vs Validation Accuracy')
plt.ylabel('Accuracy')
plt.xlabel('Epoch')
plt.legend(['Train', 'Validation'], loc='upper left')
plt.show()
```


    
![png](output_31_0.png)
    



```python
plt.plot(history.history['loss'],'g')
plt.plot(history.history['val_loss'],'b')
plt.title('Training Loss vs Validation Loss')
plt.ylabel('Loss')
plt.xlabel('Epoch')
plt.legend(['Train', 'Validation'], loc='upper left')
plt.show()
```


    
![png](output_32_0.png)
    


<a id="section-seven"></a>
## Model Testing 

The test dataset has 1698 images and to evaluate the model I have taken a handful of images from this dataset as there are no labels for faces in the dataset. 


```python
print(len(df_test["name"]),len(df_test["name"].unique()))
```

    8142 1698
    


```python
test_images = ['1114.png','1504.jpg', '0072.jpg','0012.jpg','0353.jpg','1374.jpg']
```

* Gamma Correction for making the image appear in more light.**(Gamma = 2)**
* blobFromImage creates 4-dimensional blob from image. Optionally resizes and crops image from center, subtract mean values, scales values by scalefactor, swap Blue and Red channels. [Refer OpenCV documentation]
* The blob is passed through the SSD network and detections are made with some confidence score.
* Define a threshold confidence score, above which the detection will be considered as a candidate of being a face. (In this case **confidence threshold = 0.2**)
* All the detections that qualify the confidence score are then passed to the architecture for classification into mask or non-mask image.


```python
gamma = 2.0
fig = plt.figure(figsize = (14,14))
rows = 3
cols = 2
axes = []
assign = {'0':'Mask','1':"No Mask"}
for j,im in enumerate(test_images):
    image =  cv2.imread(os.path.join(image_directory,im),1)
    image =  adjust_gamma(image, gamma=gamma)
    (h, w) = image.shape[:2]
    blob = cv2.dnn.blobFromImage(cv2.resize(image, (300,300)), 1.0, (300, 300), (104.0, 177.0, 123.0))
    cvNet.setInput(blob)
    detections = cvNet.forward()
    for i in range(0, detections.shape[2]):
        try:
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            (startX, startY, endX, endY) = box.astype("int")
            frame = image[startY:endY, startX:endX]
            confidence = detections[0, 0, i, 2]
            if confidence > 0.2:
                im = cv2.resize(frame,(img_size,img_size))
                im = np.array(im)/255.0
                im = im.reshape(1,124,124,3)
                result = model.predict(im)
                if result>0.5:
                    label_Y = 1
                else:
                    label_Y = 0
                cv2.rectangle(image, (startX, startY), (endX, endY), (0, 0, 255), 2)
                cv2.putText(image,assign[str(label_Y)] , (startX, startY-10), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (36,255,12), 2)
        
        except:pass
    axes.append(fig.add_subplot(rows, cols, j+1))
    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.show()
```


    
![png](output_38_0.png)
    


<a id="section-eight"></a>
## Conclusion
By analyzing the results it can be observed that the whole system works well for faces that have spatial dominance i.e. in image at (1,1), (1,2) and (2,1) but fails in case of (2,2) where the faces are small and occupy less space in the overall image. **To get better results, different image preprocessing techniques can be used, or confidence threshold can be kept lower, or one can try different blob size.**


