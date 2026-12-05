package deeplearning_ai.deep_learning_specialization.course1.week3_shallow_nn.activation_functions;

import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.ops.transforms.Transforms;

public class SigmoidFunctionImpl implements SigmoidFunction {

    private static final SigmoidFunction INSTANCE = new SigmoidFunctionImpl();

    private SigmoidFunctionImpl(){}

    public static SigmoidFunction create(){
        return INSTANCE;
    }

    @Override
    public INDArray apply(INDArray zMatrix) {
        INDArray minusZMatrix = zMatrix.mul(-1);
        Transforms.exp(minusZMatrix, false);
        minusZMatrix.addi(1).rdivi(1);

        return minusZMatrix;
    }

    @Override
    public INDArray dLayerOutput_dz(INDArray zMatrix) {
        INDArray sigmoidOutputMatrix = this.apply(zMatrix);
        return this.dLayerOutput_dz_with_outputMatrix(sigmoidOutputMatrix);
    }

    @Override
    public String getName() {
        return "Sigmoid";
    }

    @Override
    public INDArray dLayerOutput_dz_with_outputMatrix(INDArray layerOutputMatrix) {
        INDArray oneMinusOutputMatrix = layerOutputMatrix.mul(-1).addi(1);
        oneMinusOutputMatrix.muli(layerOutputMatrix);
        
        return oneMinusOutputMatrix;
    }
}
