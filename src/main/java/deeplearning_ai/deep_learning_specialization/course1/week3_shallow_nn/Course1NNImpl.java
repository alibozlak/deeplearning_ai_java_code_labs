package deeplearning_ai.deep_learning_specialization.course1.week3_shallow_nn;

import org.nd4j.linalg.api.ndarray.INDArray;

public class Course1NNImpl implements Course1NN {

    private NNLayer[][] layersRowMatrix;

    private static Course1NNImpl course1nn;

    private Course1NNImpl(NNLayer[][] layersRowMatrix) {
        this.layersRowMatrix = layersRowMatrix;
    }

    public static Course1NNImpl createOrGive(NNLayer[][] layersRowMatrix){
        if (course1nn == null)
            course1nn = new Course1NNImpl(layersRowMatrix);
        return course1nn;
    }

    @Override
    public INDArray apply(INDArray featureMatrix) {
        int layerCount = this.layersRowMatrix[0].length;
        INDArray predictionMatrix = this.layersRowMatrix[0][0].apply(featureMatrix);

        for (int layerIndex = 1; layerIndex < layerCount; layerIndex++)
            predictionMatrix = this.layersRowMatrix[0][layerIndex].apply(predictionMatrix);
        return predictionMatrix;
    }

    @Override
    public NNLayer[][] getLayers() {
        return this.layersRowMatrix;
    }

    @Override 
    public String toString(){
        int layerCount = this.layersRowMatrix[0].length;
        String nnString = String.format("NN Info : \n\t'layer_count' : %d,\n\t'layers' : \n", layerCount);

        for (int l = 0; l < layerCount; l++)
            nnString += String.format("Layer_%d : %s\n", l+1, this.layersRowMatrix[0][l]);
        nnString += "\n\n";

        return nnString;
    }
}
