package deeplearning_ai.deep_learning_specialization.course1.week3_shallow_nn;

import org.nd4j.linalg.api.ndarray.INDArray;

public class NNLayerImpl implements NNLayer {

    private INDArray weightMatrix;
    private INDArray biasMatrix;
    private ActivationFunction activationFunction;

    public NNLayerImpl(
        INDArray initialWeightMatrix, 
        INDArray initialBiasMatrix,
        ActivationFunction activationFunction
    ) {
        if (initialWeightMatrix.columns() != initialBiasMatrix.rows())
            throw new RuntimeException("Weight matrix column count and bias matrix row count should be equal !!");

        this.weightMatrix = initialWeightMatrix;
        this.biasMatrix = initialBiasMatrix;
        this.activationFunction = activationFunction;
    }

    @Override
    public INDArray apply(INDArray featureMatrix) {
        INDArray zMatrix = LayerAffinPart.applyForwardPass(this.weightMatrix, this.biasMatrix, featureMatrix);
        return this.activationFunction.apply(zMatrix);
    }

    @Override
    public INDArray getWeights() {
        return this.weightMatrix;
    }

    @Override
    public INDArray getBiases() {
        return this.biasMatrix;
    }

    @Override
    public void updateWeights(INDArray newWeightMatrix) {
        this.validateNewWeightMatrixDimension(newWeightMatrix);
        this.weightMatrix = newWeightMatrix;
    }

    @Override
    public void updateBiases(INDArray newBiasMatrix) {
        this.validateNewBiasMatrixDimension(newBiasMatrix);
        this.biasMatrix = newBiasMatrix;
    }

    @Override
    public ActivationFunction getActivationFunction() {
        return this.activationFunction;
    }

    @Override
    public void changeActivationFunction(ActivationFunction newActivationFunction) {
        this.activationFunction = newActivationFunction;
    }

    @Override 
    public String toString() {
        int weightMatrixColumnCount = this.weightMatrix.columns();
        int weightMatrixRowCount = this.weightMatrix.rows();
        String activationFunctionName = this.activationFunction.getName();

        String layerString = String.format("{weight_matrix : (%d x %d) dimension, bias_matrix : (%d x %d) dimension, activation_func : %s}", 
            weightMatrixRowCount, weightMatrixColumnCount, weightMatrixColumnCount, 1, activationFunctionName
        );
        return layerString;
    }

    public void validateNewWeightMatrixDimension(INDArray newWeightMatrix){
        int weightMatrixColumnCount = this.weightMatrix.columns();
        int weightMatrixRowCount = this.weightMatrix.rows();

        if (weightMatrixColumnCount != newWeightMatrix.columns())
            throw new RuntimeException("New weight matrix column count mismatch!!");
        if (weightMatrixRowCount != newWeightMatrix.rows())
            throw new RuntimeException("New weight matrix row count mismatch!!");
    }

    public void validateNewBiasMatrixDimension(INDArray newBiasMatrix){
        int biasMatrixRowCount = this.biasMatrix.rows();

        if (newBiasMatrix.rows() != biasMatrixRowCount)
            throw new RuntimeException("New bias matrix row count mismatch!!");
        if (newBiasMatrix.columns() != 1)
            throw new RuntimeException("New bias matrix column count is not 1 !!");
    }

    @Override
    public INDArray dLayerOutputMatrix_dLayerInputMatrix(INDArray layerInputMatrix) {
        INDArray dLayerOutputDzMatrix = this.dLayerOutput_dz(layerInputMatrix);
        return dLayerOutputDzMatrix.muli( this.weightMatrix.transpose() );
    }

    @Override
    public INDArray dLayerOutputMatrix_dW(INDArray layerInputMatrix) {
        INDArray dLayerOutputDzMatrix = this.dLayerOutput_dz(layerInputMatrix);
        return dLayerOutputDzMatrix.mmul( layerInputMatrix.transpose() );
    }

    private INDArray dLayerOutput_dz(INDArray layerInputMatrix) {
        INDArray zMatrix = LayerAffinPart.applyForwardPass(this.weightMatrix, this.biasMatrix, layerInputMatrix);
        return this.activationFunction.dLayerOutput_dz(zMatrix);
    }
}
