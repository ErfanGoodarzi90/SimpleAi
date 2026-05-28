# --- Configuration ---
# Training data representing the target linear relationship (y = 2x)
input_data = [1, 2, 3, 4, 5]
expected_output_data = [3, 6, 9, 12, 14]

# Initial weight parameter to be optimized during the training process
initial_weight = 1.0 
current_weight = initial_weight

# Training configuration
max_epochs = 1000 
current_epoch = 0
is_trained = False

# --- Training Loop ---
print("Starting the training process...")

while not is_trained:
    for i in range(len(input_data)):
        # 1. Prediction: Calculate the output based on current weight
        predicted_value = input_data[i] * current_weight

        # 2. Weight Adjustment (Simplified Gradient Descent approximation)
        # Increase or decrease the weight based on the prediction error
        if predicted_value < expected_output_data[i]:
            current_weight *= 1.01  # Increase weight by 1%
        elif predicted_value > expected_output_data[i]:
            current_weight *= 0.99  # Decrease weight by 1%

    current_epoch += 1

    # Check if maximum training epochs reached
    if current_epoch >= max_epochs:
        is_trained = True
        print(f"Training completed after {current_epoch} epochs.")
        print(f"Final learned weight: {current_weight:.4f}")

# --- Inference Loop ---
# Ready to make predictions with the trained model
print("\nModel is ready. Enter a number to predict or 'q' to quit.")

while True:
    try:
        user_input = input("Enter a number: ")
        
        if user_input.lower() == 'q':
            break
            
        value = float(user_input)
        prediction = value * current_weight
        print(f"Prediction for {value}: {prediction:.4f}")

    except ValueError:
        print("Invalid input. Please enter a numeric value.")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
