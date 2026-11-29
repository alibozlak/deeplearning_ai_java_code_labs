package deeplearning_ai.deep_learning_specialization.course1.week2.part_1;

public class SigmoidFunctionImpl implements SigmoidFunction {

    private static SigmoidFunction sigmoidFunction;

    private SigmoidFunctionImpl(){}

    public static SigmoidFunction create(){
        if (sigmoidFunction == null)
            sigmoidFunction = new SigmoidFunctionImpl();
        return sigmoidFunction;
    }

    @Override
    public Double apply(Double z) {
        return 1 / (1 + Math.exp(-z));
    }
    
}
