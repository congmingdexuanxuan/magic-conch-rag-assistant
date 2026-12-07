package com.spongebob.magic_conch_backend.config;

import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;
import org.springframework.web.client.RestTemplate;
import org.springframework.boot.web.client.RestTemplateBuilder;
import org.springframework.http.client.SimpleClientHttpRequestFactory;
import org.springframework.http.client.ClientHttpResponse;
import org.springframework.web.client.DefaultResponseErrorHandler;
import org.springframework.web.client.RestClientException;
import java.io.IOException;
import java.net.HttpURLConnection;
import java.net.Proxy;
import java.time.Duration;

@Configuration
public class RestTemplateConfig {
    
    @Bean
    public RestTemplate restTemplate(RestTemplateBuilder builder) {
        return builder.requestFactory(() -> {
            var factory = new SimpleClientHttpRequestFactory() {
                @Override
                protected void prepareConnection(HttpURLConnection connection, String method) throws IOException {
                    super.prepareConnection(connection, method);
                    connection.setInstanceFollowRedirects(false);
                }
            };
            factory.setProxy(Proxy.NO_PROXY);
            return factory;
        }).setConnectTimeout(Duration.ofSeconds(3)).setReadTimeout(Duration.ofSeconds(120))
          .errorHandler(new DefaultResponseErrorHandler() {
              @Override
              public void handleError(ClientHttpResponse response) throws IOException {
                  // Don't buffer upstream error bodies or include them in exceptions.
                  throw new RestClientException("Local Agent HTTP " + response.getStatusCode().value());
              }
          }).build();
    }
}
