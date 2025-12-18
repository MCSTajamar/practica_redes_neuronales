"""
Menú para Redes Neuronales SUPERVISADAS
"""

def menu_supervisada():
    """Menú de opciones para redes supervisadas"""
    while True:
        print("\n" + "="*60)
        print("REDES NEURONALES SUPERVISADAS (BACKPROPAGATION)")
        print("="*60)
        print("\n1. Implementación Propia (NumPy)")
        print("2. Usando TensorFlow/Keras")
        print("3. Usando PyTorch")
        print("4. Entrenar y Comparar")
        print("5. Volver al menú principal")
        print("\n" + "-"*60)
        
        opcion = input("Selecciona una opción (1-5): ").strip()
        
        if opcion == "1":
            entrenar_propia()
        elif opcion == "2":
            entrenar_tensorflow()
        elif opcion == "3":
            entrenar_pytorch()
        elif opcion == "4":
            comparar_supervisados()
        elif opcion == "5":
            break
        else:
            print("❌ Opción no válida.")


def entrenar_propia():
    """Entrenar con implementación propia"""
    print("\n" + "="*60)
    print("BACKPROPAGATION - IMPLEMENTACIÓN PROPIA")
    print("="*60)
    print("\nFuncionalidad en desarrollo...")
    print("Opciones:")
    print("- Dataset: Weather / MNIST")
    print("- Parámetros: Learning Rate, Épocas, Hidden Layers")
    input("\nPresiona Enter para continuar...")


def entrenar_tensorflow():
    """Entrenar con TensorFlow/Keras"""
    print("\n" + "="*60)
    print("BACKPROPAGATION - TENSORFLOW/KERAS")
    print("="*60)
    print("\nFuncionalidad en desarrollo...")
    print("Opciones:")
    print("- Dataset: Weather / MNIST")
    print("- Arquitectura: Dense Layers, Activations")
    print("- Parámetros: Learning Rate, Batch Size, Épocas")
    input("\nPresiona Enter para continuar...")


def entrenar_pytorch():
    """Entrenar con PyTorch"""
    print("\n" + "="*60)
    print("BACKPROPAGATION - PYTORCH")
    print("="*60)
    print("\nFuncionalidad en desarrollo...")
    print("Opciones:")
    print("- Dataset: Weather / MNIST")
    print("- Arquitectura: Linear Layers, Activations")
    print("- Parámetros: Learning Rate, Batch Size, Épocas")
    input("\nPresiona Enter para continuar...")


def comparar_supervisados():
    """Comparar resultados de modelos supervisados"""
    print("\n" + "="*60)
    print("COMPARACIÓN SUPERVISADOS")
    print("="*60)
    print("\nFuncionalidad en desarrollo...")
    print("Comparativas:")
    print("- Propia vs TensorFlow vs PyTorch")
    print("- Tiempo de entrenamiento")
    print("- Precisión/Accuracy")
    print("- Consumo de memoria")
    input("\nPresiona Enter para continuar...")
