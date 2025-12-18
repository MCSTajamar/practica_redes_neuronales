"""
Red Neuronal con TensorFlow/Keras
"""

import numpy as np
import time
from typing import Tuple, Dict
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Sequential
from tensorflow.keras.optimizers import Adam, SGD
from tensorflow.keras.callbacks import EarlyStopping


class RedNeuronalTensorFlow:
    """Red Neuronal usando TensorFlow/Keras"""
    
    def __init__(self, capas: list, activaciones: list = None, seed: int = None):
        """
        Inicializar red neuronal
        
        Args:
            capas: Lista con número de neuronas por capa [entrada, oculta1, ..., salida]
            activaciones: Activaciones por capa
            seed: Semilla para reproducibilidad
        """
        if seed is not None:
            np.random.seed(seed)
            tf.random.set_seed(seed)
        
        # Activaciones por defecto
        if activaciones is None:
            activaciones = ['relu'] * (len(capas) - 2) + ['linear']
        
        self.activaciones = activaciones
        self.capas = capas
        self.modelo = self._construir_modelo(capas, activaciones)
    
    def _construir_modelo(self, capas: list, activaciones: list) -> Sequential:
        """Construir modelo secuencial"""
        modelo = Sequential()
        
        # Primera capa
        modelo.add(layers.Dense(capas[1], activation=activaciones[0], input_dim=capas[0]))
        
        # Capas ocultas
        for i in range(1, len(capas) - 1):
            modelo.add(layers.Dense(capas[i + 1], activation=activaciones[i]))
        
        return modelo
    
    def compilar(self, optimizador: str = 'adam', tasa_aprendizaje: float = 0.01, 
                 perdida: str = 'mse', metricas: list = None):
        """
        Compilar modelo
        
        Args:
            optimizador: 'adam' o 'sgd'
            tasa_aprendizaje: Learning rate
            perdida: 'mse', 'mae', 'categorical_crossentropy'
            metricas: Métricas a monitorear
        """
        if metricas is None:
            metricas = ['mae']
        
        if optimizador.lower() == 'adam':
            opt = Adam(learning_rate=tasa_aprendizaje)
        else:
            opt = SGD(learning_rate=tasa_aprendizaje)
        
        self.modelo.compile(optimizer=opt, loss=perdida, metrics=metricas)
    
    def entrenar(self, X_train: np.ndarray, y_train: np.ndarray,
                 X_val: np.ndarray = None, y_val: np.ndarray = None,
                 epocas: int = 100, batch_size: int = 32, 
                 verbose: int = 0) -> Dict:
        """
        Entrenar el modelo
        
        Args:
            X_train: Datos de entrenamiento
            y_train: Etiquetas de entrenamiento
            X_val: Datos de validación
            y_val: Etiquetas de validación
            epocas: Número de épocas
            batch_size: Tamaño del batch
            verbose: Nivel de verbosidad
        
        Returns:
            Historial de entrenamiento
        """
        inicio = time.time()
        
        # Callback de early stopping
        callbacks = []
        if X_val is not None and y_val is not None:
            callbacks.append(EarlyStopping(
                monitor='val_loss',
                patience=20,
                restore_best_weights=True
            ))
        
        # Entrenar
        validation_data = None
        if X_val is not None and y_val is not None:
            validation_data = (X_val, y_val)
        
        historial = self.modelo.fit(
            X_train, y_train,
            validation_data=validation_data,
            epochs=epocas,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=verbose
        )
        
        tiempo_total = time.time() - inicio
        
        return {
            'historial': historial.history,
            'tiempo_entrenamiento': tiempo_total,
            'epocas_completadas': len(historial.history['loss'])
        }
    
    def predecir(self, X: np.ndarray) -> np.ndarray:
        """Realizar predicciones"""
        return self.modelo.predict(X, verbose=0)
    
    def evaluar(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict:
        """
        Evaluar el modelo
        
        Args:
            X_test: Datos de prueba
            y_test: Etiquetas de prueba
        
        Returns:
            Métricas de evaluación
        """
        resultados = self.modelo.evaluate(X_test, y_test, verbose=0)
        
        y_pred = self.predecir(X_test)
        
        if y_test.shape[1] > 1:  # Clasificación
            y_pred_classes = np.argmax(y_pred, axis=1)
            y_true_classes = np.argmax(y_test, axis=1)
            accuracy = np.mean(y_pred_classes == y_true_classes)
            
            return {
                'perdida': resultados[0],
                'mae': resultados[1],
                'accuracy': accuracy
            }
        else:  # Regresión
            mse = np.mean((y_pred - y_test) ** 2)
            rmse = np.sqrt(mse)
            
            return {
                'perdida': resultados[0],
                'mae': resultados[1],
                'mse': mse,
                'rmse': rmse
            }
    
    def obtener_pesos(self):
        """Obtener pesos del modelo"""
        return self.modelo.get_weights()
    
    def guardar(self, ruta: str):
        """Guardar modelo"""
        self.modelo.save(ruta)
        print(f"✅ Modelo guardado en: {ruta}")
    
    def cargar(self, ruta: str):
        """Cargar modelo"""
        self.modelo = keras.models.load_model(ruta)
        print(f"✅ Modelo cargado desde: {ruta}")


class RedConvolucionalTensorFlow:
    """Red Neuronal Convolucional para MNIST"""
    
    def __init__(self, seed: int = None):
        """Inicializar red convolucional"""
        if seed is not None:
            np.random.seed(seed)
            tf.random.set_seed(seed)
        
        self.modelo = self._construir_modelo()
    
    def _construir_modelo(self) -> Sequential:
        """Construir modelo CNN"""
        modelo = Sequential([
            layers.Reshape((8, 8, 1), input_shape=(64,)),
            
            layers.Conv2D(32, kernel_size=(3, 3), activation='relu'),
            layers.MaxPooling2D(pool_size=(2, 2)),
            
            layers.Conv2D(64, kernel_size=(3, 3), activation='relu'),
            layers.MaxPooling2D(pool_size=(2, 2)),
            
            layers.Flatten(),
            layers.Dense(128, activation='relu'),
            layers.Dense(10, activation='softmax')
        ])
        
        return modelo
    
    def compilar(self, optimizador: str = 'adam', tasa_aprendizaje: float = 0.001):
        """Compilar modelo"""
        if optimizador.lower() == 'adam':
            opt = Adam(learning_rate=tasa_aprendizaje)
        else:
            opt = SGD(learning_rate=tasa_aprendizaje)
        
        self.modelo.compile(
            optimizer=opt,
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
    
    def entrenar(self, X_train: np.ndarray, y_train: np.ndarray,
                 X_val: np.ndarray = None, y_val: np.ndarray = None,
                 epocas: int = 100, batch_size: int = 32) -> Dict:
        """Entrenar modelo"""
        inicio = time.time()
        
        validation_data = None
        if X_val is not None and y_val is not None:
            validation_data = (X_val, y_val)
        
        historial = self.modelo.fit(
            X_train, y_train,
            validation_data=validation_data,
            epochs=epocas,
            batch_size=batch_size,
            verbose=0
        )
        
        tiempo_total = time.time() - inicio
        
        return {
            'historial': historial.history,
            'tiempo_entrenamiento': tiempo_total,
            'epocas_completadas': len(historial.history['loss'])
        }
    
    def predecir(self, X: np.ndarray) -> np.ndarray:
        """Realizar predicciones"""
        return self.modelo.predict(X, verbose=0)
    
    def evaluar(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict:
        """Evaluar modelo"""
        resultados = self.modelo.evaluate(X_test, y_test, verbose=0)
        
        y_pred = self.predecir(X_test)
        y_pred_classes = np.argmax(y_pred, axis=1)
        y_true_classes = np.argmax(y_test, axis=1)
        accuracy = np.mean(y_pred_classes == y_true_classes)
        
        return {
            'perdida': resultados[0],
            'accuracy': resultados[1],
            'accuracy_custom': accuracy
        }
