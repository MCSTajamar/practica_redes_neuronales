"""
Red Neuronal con PyTorch
"""

import numpy as np
import time
from typing import Tuple, Dict
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset


class RedNeuronalPyTorch(nn.Module):
    """Red Neuronal usando PyTorch"""
    
    def __init__(self, capas: list, activaciones: list = None, seed: int = None):
        """
        Inicializar red neuronal
        
        Args:
            capas: Lista con número de neuronas por capa
            activaciones: Activaciones por capa
            seed: Semilla para reproducibilidad
        """
        super(RedNeuronalPyTorch, self).__init__()
        
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)
        
        # Activaciones por defecto
        if activaciones is None:
            activaciones = ['relu'] * (len(capas) - 2) + ['lineal']
        
        self.activaciones = activaciones
        self.capas_list = nn.ModuleList()
        self.dispositivo = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Crear capas
        for i in range(len(capas) - 1):
            self.capas_list.append(nn.Linear(capas[i], capas[i + 1]))
        
        self.to(self.dispositivo)
    
    def forward(self, x):
        """Forward pass"""
        for i, capa in enumerate(self.capas_list):
            x = capa(x)
            
            # Aplicar activación (excepto en la última capa)
            if i < len(self.capas_list) - 1:
                if self.activaciones[i] == 'relu':
                    x = torch.relu(x)
                elif self.activaciones[i] == 'tanh':
                    x = torch.tanh(x)
                elif self.activaciones[i] == 'sigmoide':
                    x = torch.sigmoid(x)
        
        return x
    
    def entrenar_modo(self, modo: bool = True):
        """Cambiar modo entrenamiento"""
        self.train(modo)
    
    def entrenar(self, X_train: np.ndarray, y_train: np.ndarray,
                 X_val: np.ndarray = None, y_val: np.ndarray = None,
                 epocas: int = 100, batch_size: int = 32,
                 tasa_aprendizaje: float = 0.01, 
                 tipo_perdida: str = 'mse', verbose: bool = True) -> Dict:
        """
        Entrenar el modelo
        
        Args:
            X_train: Datos de entrenamiento
            y_train: Etiquetas de entrenamiento
            X_val: Datos de validación
            y_val: Etiquetas de validación
            epocas: Número de épocas
            batch_size: Tamaño del batch
            tasa_aprendizaje: Learning rate
            tipo_perdida: 'mse' o 'crossentropy'
            verbose: Mostrar progreso
        
        Returns:
            Historial de entrenamiento
        """
        inicio = time.time()
        
        # Definir pérdida y optimizador
        if tipo_perdida == 'mse':
            criterio = nn.MSELoss()
        elif tipo_perdida == 'crossentropy':
            criterio = nn.CrossEntropyLoss()
        else:
            criterio = nn.MSELoss()
        
        optimizador = optim.Adam(self.parameters(), lr=tasa_aprendizaje)
        
        # Crear dataloaders
        X_train_tensor = torch.from_numpy(X_train).float().to(self.dispositivo)
        y_train_tensor = torch.from_numpy(y_train).float().to(self.dispositivo)
        
        dataset_train = TensorDataset(X_train_tensor, y_train_tensor)
        dataloader_train = DataLoader(dataset_train, batch_size=batch_size, shuffle=True)
        
        historial_perdida = []
        historial_acc = []
        
        for epoca in range(epocas):
            # Entrenamiento
            self.train()
            perdida_epoca = 0
            num_batches = 0
            
            for X_batch, y_batch in dataloader_train:
                # Forward
                y_pred = self(X_batch)
                perdida = criterio(y_pred, y_batch)
                
                # Backward
                optimizador.zero_grad()
                perdida.backward()
                optimizador.step()
                
                perdida_epoca += perdida.item()
                num_batches += 1
            
            perdida_promedio = perdida_epoca / num_batches
            historial_perdida.append(perdida_promedio)
            
            # Validación
            if X_val is not None and y_val is not None:
                self.eval()
                with torch.no_grad():
                    X_val_tensor = torch.from_numpy(X_val).float().to(self.dispositivo)
                    y_val_tensor = torch.from_numpy(y_val).float().to(self.dispositivo)
                    
                    y_val_pred = self(X_val_tensor)
                    
                    # Calcular accuracy
                    y_val_pred_classes = torch.argmax(y_val_pred, dim=1)
                    y_val_classes = torch.argmax(y_val_tensor, dim=1)
                    acc_val = (y_val_pred_classes == y_val_classes).float().mean().item()
                    historial_acc.append(acc_val)
                    
                    if verbose and (epoca + 1) % max(1, epocas // 10) == 0:
                        print(f"Época {epoca + 1}/{epocas} - Pérdida: {perdida_promedio:.6f} - Acc Val: {acc_val:.4f}")
            else:
                if verbose and (epoca + 1) % max(1, epocas // 10) == 0:
                    print(f"Época {epoca + 1}/{epocas} - Pérdida: {perdida_promedio:.6f}")
        
        tiempo_total = time.time() - inicio
        
        return {
            'historial_perdida': historial_perdida,
            'historial_acc': historial_acc,
            'tiempo_entrenamiento': tiempo_total
        }
    
    def predecir(self, X: np.ndarray) -> np.ndarray:
        """Realizar predicciones"""
        self.eval()
        with torch.no_grad():
            X_tensor = torch.from_numpy(X).float().to(self.dispositivo)
            y_pred = self(X_tensor)
            return y_pred.cpu().numpy()
    
    def evaluar(self, X_test: np.ndarray, y_test: np.ndarray, 
                tipo_tarea: str = 'clasificacion') -> Dict:
        """
        Evaluar el modelo
        
        Args:
            X_test: Datos de prueba
            y_test: Etiquetas de prueba
            tipo_tarea: 'clasificacion' o 'regresion'
        
        Returns:
            Métricas de evaluación
        """
        y_pred = self.predecir(X_test)
        
        if tipo_tarea == 'clasificacion':
            y_pred_classes = np.argmax(y_pred, axis=1)
            y_true_classes = np.argmax(y_test, axis=1)
            accuracy = np.mean(y_pred_classes == y_true_classes)
            
            return {'accuracy': accuracy}
        else:
            mse = np.mean((y_pred - y_test) ** 2)
            rmse = np.sqrt(mse)
            
            return {'mse': mse, 'rmse': rmse}


class RedConvolucionalPyTorch(nn.Module):
    """Red Neuronal Convolucional para MNIST con PyTorch"""
    
    def __init__(self, seed: int = None):
        """Inicializar red convolucional"""
        super(RedConvolucionalPyTorch, self).__init__()
        
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)
        
        self.dispositivo = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Capas convolucionales
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.pool1 = nn.MaxPool2d(2, 2)
        
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool2 = nn.MaxPool2d(2, 2)
        
        # Capas densas
        self.fc1 = nn.Linear(64 * 2 * 2, 128)
        self.fc2 = nn.Linear(128, 10)
        
        self.to(self.dispositivo)
    
    def forward(self, x):
        """Forward pass"""
        # Conv1 + ReLU + Pool
        x = self.pool1(torch.relu(self.conv1(x)))
        
        # Conv2 + ReLU + Pool
        x = self.pool2(torch.relu(self.conv2(x)))
        
        # Flatten
        x = x.view(x.size(0), -1)
        
        # Dense layers
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        
        return x
    
    def entrenar(self, X_train: np.ndarray, y_train: np.ndarray,
                 X_val: np.ndarray = None, y_val: np.ndarray = None,
                 epocas: int = 100, batch_size: int = 32,
                 tasa_aprendizaje: float = 0.001) -> Dict:
        """Entrenar modelo"""
        inicio = time.time()
        
        criterio = nn.CrossEntropyLoss()
        optimizador = optim.Adam(self.parameters(), lr=tasa_aprendizaje)
        
        # Reshapear datos para CNN (batch, 1, 8, 8)
        X_train_reshaped = X_train.reshape(-1, 1, 8, 8)
        X_train_tensor = torch.from_numpy(X_train_reshaped).float().to(self.dispositivo)
        y_train_tensor = torch.from_numpy(np.argmax(y_train, axis=1)).long().to(self.dispositivo)
        
        dataset_train = TensorDataset(X_train_tensor, y_train_tensor)
        dataloader_train = DataLoader(dataset_train, batch_size=batch_size, shuffle=True)
        
        historial_perdida = []
        historial_acc = []
        
        for epoca in range(epocas):
            self.train()
            perdida_epoca = 0
            num_batches = 0
            
            for X_batch, y_batch in dataloader_train:
                y_pred = self(X_batch)
                perdida = criterio(y_pred, y_batch)
                
                optimizador.zero_grad()
                perdida.backward()
                optimizador.step()
                
                perdida_epoca += perdida.item()
                num_batches += 1
            
            perdida_promedio = perdida_epoca / num_batches
            historial_perdida.append(perdida_promedio)
            
            # Validación
            if X_val is not None and y_val is not None:
                self.eval()
                with torch.no_grad():
                    X_val_reshaped = X_val.reshape(-1, 1, 8, 8)
                    X_val_tensor = torch.from_numpy(X_val_reshaped).float().to(self.dispositivo)
                    y_val_pred = self(X_val_tensor)
                    
                    y_val_pred_classes = torch.argmax(y_val_pred, dim=1).cpu().numpy()
                    y_val_classes = np.argmax(y_val, axis=1)
                    acc_val = np.mean(y_val_pred_classes == y_val_classes)
                    historial_acc.append(acc_val)
                    
                    if (epoca + 1) % max(1, epocas // 10) == 0:
                        print(f"Época {epoca + 1}/{epocas} - Pérdida: {perdida_promedio:.6f} - Acc Val: {acc_val:.4f}")
        
        tiempo_total = time.time() - inicio
        
        return {
            'historial_perdida': historial_perdida,
            'historial_acc': historial_acc,
            'tiempo_entrenamiento': tiempo_total
        }
    
    def predecir(self, X: np.ndarray) -> np.ndarray:
        """Realizar predicciones"""
        self.eval()
        with torch.no_grad():
            X_reshaped = X.reshape(-1, 1, 8, 8)
            X_tensor = torch.from_numpy(X_reshaped).float().to(self.dispositivo)
            y_pred = self(X_tensor)
            return y_pred.cpu().numpy()
    
    def evaluar(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict:
        """Evaluar modelo"""
        y_pred = self.predecir(X_test)
        y_pred_classes = np.argmax(y_pred, axis=1)
        y_true_classes = np.argmax(y_test, axis=1)
        accuracy = np.mean(y_pred_classes == y_true_classes)
        
        return {'accuracy': accuracy}
