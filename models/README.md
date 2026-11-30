# Modelo de referencia MediaPipe

Descargar una vez desde la raíz:

```bash
mkdir -p models
curl -fL https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task -o models/hand_landmarker.task
sha256sum models/hand_landmarker.task
```

SHA-256 verificado en la ejecución local reportada: `fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1`. Variante float16 v1, CPU, VIDEO, una mano. Todos usamos los mismos pesos. Si la huella cambia, no reutilizar caché antigua; verificar archivo. No descargar durante la demo. Pesos fuera de Git, distribución según licencia e instrucciones del equipo.
