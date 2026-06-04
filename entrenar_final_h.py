from ultralytics import YOLO

model = YOLO("experto_cascos.pt") 

if __name__ == '__main__':
    model.train(
        data="data.yaml", 
        epochs=50, 
        imgsz=640,
        project="Proyecto_UAEMex",
        name="Detector_Cascos_Hector"
    )