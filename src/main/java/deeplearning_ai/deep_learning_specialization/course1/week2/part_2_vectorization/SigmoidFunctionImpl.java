package deeplearning_ai.deep_learning_specialization.course1.week2.part_2_vectorization;

import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.ops.transforms.Transforms;

public class SigmoidFunctionImpl implements SigmoidFunction {

    private static SigmoidFunction sigmoidFunction;

    private SigmoidFunctionImpl(){}

    public static SigmoidFunction create(){
        if (sigmoidFunction == null)
            sigmoidFunction = new SigmoidFunctionImpl();
        return sigmoidFunction;
    }

    @Override
    public INDArray apply(INDArray zVector) {
        INDArray zVectorOther = zVector.mul(-1.0);
        Transforms.exp(zVectorOther, false);
        zVectorOther.addi(1.0);
        zVectorOther.rdivi(1.0);
        
        return zVectorOther;
    }
}
