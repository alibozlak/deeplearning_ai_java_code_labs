package deeplearning_ai.deep_learning_specialization.course1.week3_shallow_nn.activation_functions;

import deeplearning_ai.deep_learning_specialization.course1.week3_shallow_nn.ActivationFunction;

public interface LeakyReLU extends ActivationFunction {    

    float getLeakyEpsilon();
    void updateLeakyEpsilon(float newEpsilon);
}
