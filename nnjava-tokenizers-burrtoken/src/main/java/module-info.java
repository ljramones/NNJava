/**
 * Optional BurrToken provider. Callers select it explicitly by ID; no BurrToken type crosses the NNJava tokenizer API.
 */
module org.dynamisengine.nn.tokenizers.burrtoken {
    requires org.dynamisengine.nn.tokenizers;
    requires org.dynamisengine.nn.formats;
    requires org.dynamisengine.burrtoken;
    provides org.dynamisengine.nn.tokenizers.TokenizerProvider with org.dynamisengine.nn.tokenizers.burrtoken.BurrTokenProvider;
}
