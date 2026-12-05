package deeplearning_ai.deep_learning_specialization.course1.week3_shallow_nn.activation_functions;

import org.nd4j.linalg.api.ndarray.INDArray;

public interface CanDerivativeWithOutputMatrix {
    
    INDArray dLayerOutput_dz_with_outputMatrix(INDArray layerOutputMatrix);
}
