package deeplearning_ai.deep_learning_specialization.course1.week3_shallow_nn;

import java.util.function.Function;

import org.nd4j.linalg.api.ndarray.INDArray;

public interface NNLayer extends Function<INDArray, INDArray> {
    
    /**
     * 
     * @return <b>Weight_Matrix : (Feature_Count x Neuron_Count)</b>
     */
    INDArray getWeights();

    /**
     * 
     * @return <b>Bias_Matrix : (Neuron_Count x 1)(Column Matrix, Not vector!!)
     */
    INDArray getBiases();

    void updateWeights(INDArray newWeightMatrix);
    void updateBiases(INDArray newBiasMatrix);

    ActivationFunction getActivationFunction();
    void changeActivationFunction(ActivationFunction newActivationFunction);

    /**
     * 
     * @param layerInputMatrix Should be <b>(previous_layer_neuron_count x sample_count) dimension matrix</b>
     * @return <b>(this_layers_neuron_count x previous_layers_neuron_count) dimension matrix</b>
     */
    INDArray dLayerOutputMatrix_dLayerInputMatrix(INDArray layerInputMatrix);

    /**
     * 
     * @param layerInputMatrix Should be <b>(previous_layer_neuron_count x sample_count) dimension matrix</b>
     * @return <b>(this_layers_neuron_count x previous_layers_neuron_count) dimension matrix</b>
     */
    INDArray dLayerOutputMatrix_dW(INDArray layerInputMatrix);
}
