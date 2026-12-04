package deeplearning_ai.deep_learning_specialization.course1.week3_shallow_nn.cost_calculators;

import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.ops.transforms.Transforms;

import deeplearning_ai.deep_learning_specialization.course1.week3_shallow_nn.ArtificialNeuralNetwork;
import deeplearning_ai.deep_learning_specialization.course1.week3_shallow_nn.CostCalculator;

public class BinaryCrossEntropy implements CostCalculator {

    private static BinaryCrossEntropy binaryCrossEntropy;

    private BinaryCrossEntropy(){}

    public static BinaryCrossEntropy createOrGive(){
        if (binaryCrossEntropy == null)
            binaryCrossEntropy = new BinaryCrossEntropy();
        return binaryCrossEntropy;
    }

    @Override
    public float calculateCost(
        ArtificialNeuralNetwork artificialNeuralNetwork, 
        INDArray featureMatrix,
        INDArray labelMatrix
    ) {
        INDArray nnPredicitonMatrix = artificialNeuralNetwork.apply(featureMatrix);
        INDArray oneMinusPredictionMatrix = nnPredicitonMatrix.mul(-1).addi(1);
        Transforms.log(nnPredicitonMatrix, false);
        Transforms.log(oneMinusPredictionMatrix, false);

        nnPredicitonMatrix.muli(labelMatrix);
        INDArray oneMinusLabelMatrix = labelMatrix.mul(-1).addi(1);     
        oneMinusPredictionMatrix.muli(oneMinusLabelMatrix);
        
        nnPredicitonMatrix.addi(oneMinusPredictionMatrix);
        nnPredicitonMatrix.muli(-1);
        
        float cost = nnPredicitonMatrix.meanNumber().floatValue();
        return cost;
    }
}
