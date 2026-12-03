package deeplearning_ai.deep_learning_specialization.course1.week3_shallow_nn;

import org.nd4j.linalg.api.ndarray.INDArray;

public interface LayerAffinPart {

    /**
     * 
     * @param weightMatrix Should be <b>(datas'_feature_count x layer_neuron_count) dimension matrix</b>
     * @param biasMatrix Should be <b>(layer_neuron_count x 1) dimension matrix</b>
     * @param featureMatrix Should be <b>(datas'_feature_count x sample_count) dimension matrix</b>
     * @return Has been returns <b>(layer_neuron_count x sample_count) dimension matrix</b>
     */
    public static INDArray applyForwardPass(
        INDArray weightMatrix, 
        INDArray biasMatrix,
        INDArray featureMatrix
    ) {
        INDArray transposeWeightMatrix = weightMatrix.transpose();

        // INDArray library applies 'Broadcasting' : 
        return transposeWeightMatrix.mmul(featureMatrix).addi(biasMatrix);
    }
}
