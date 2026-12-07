package com.spongebob.magic_conch_backend.controller.chat;

import jakarta.servlet.http.HttpServletRequest;
import org.springframework.http.CacheControl;
import org.springframework.http.HttpMethod;
import org.springframework.http.HttpStatus;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.client.RestClientException;
import org.springframework.web.client.RestTemplate;

import java.net.InetAddress;
import java.net.URI;
import java.net.UnknownHostException;
import java.util.Arrays;
import java.util.Enumeration;
import java.util.List;
import java.util.Locale;
import java.util.regex.Pattern;

import static com.spongebob.magic_conch_backend.service.impl.chat.ChatServiceImpl.VISUAL_REF;

@RestController
public class WorkbenchVisualController {
    private static final URI AGENT_VISUAL = URI.create("http://127.0.0.1:8000/api/workbench/visual?assetRef=" + VISUAL_REF);
    private static final int MAX_BYTES = 5 * 1024 * 1024;
    private static final Pattern LOCAL_HOST = Pattern.compile("(?i)(?:localhost|127\\.0\\.0\\.1|\\[::1\\])(?::[0-9]{1,5})?");
    private static final byte[] PNG_SIGNATURE = {(byte) 0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a};
    private final RestTemplate agent;

    public WorkbenchVisualController(RestTemplate agent) {
        this.agent = agent;
    }

    @GetMapping("/chat/visual")
    public ResponseEntity<byte[]> visual(@RequestParam(required = false) String assetRef, HttpServletRequest request) {
        if (!isLocal(request)) return ResponseEntity.status(HttpStatus.FORBIDDEN).build();
        if (!"GET".equals(request.getMethod())) return ResponseEntity.status(HttpStatus.METHOD_NOT_ALLOWED).build();
        if (!VISUAL_REF.equals(assetRef)) return ResponseEntity.notFound().build();

        try {
            return agent.execute(AGENT_VISUAL, HttpMethod.GET,
                    req -> req.getHeaders().setAccept(List.of(MediaType.IMAGE_PNG, MediaType.IMAGE_JPEG)), response -> {
                        var headers = response.getHeaders();
                        var mime = headers.getContentType();
                        if (!response.getStatusCode().is2xxSuccessful()
                                || !(MediaType.IMAGE_PNG.equals(mime) || MediaType.IMAGE_JPEG.equals(mime))
                                || headers.getContentLength() > MAX_BYTES) return unavailable();
                        byte[] bytes = response.getBody().readNBytes(MAX_BYTES + 1);
                        if (bytes.length > MAX_BYTES || !matchesImage(mime, bytes)) return unavailable();
                        return ResponseEntity.ok().contentType(mime).cacheControl(CacheControl.noStore())
                                .header("X-Content-Type-Options", "nosniff").body(bytes);
                    });
        } catch (RestClientException | IllegalArgumentException e) {
            return unavailable();
        }
    }

    private static boolean matchesImage(MediaType mime, byte[] bytes) {
        if (MediaType.IMAGE_PNG.equals(mime)) {
            return bytes.length > PNG_SIGNATURE.length && Arrays.equals(bytes, 0, PNG_SIGNATURE.length,
                    PNG_SIGNATURE, 0, PNG_SIGNATURE.length);
        }
        return bytes.length > 3 && bytes[0] == (byte) 0xff && bytes[1] == (byte) 0xd8 && bytes[2] == (byte) 0xff;
    }

    private static ResponseEntity<byte[]> unavailable() {
        return ResponseEntity.status(HttpStatus.BAD_GATEWAY).build();
    }

    private static boolean isLocal(HttpServletRequest request) {
        String host = request.getHeader("Host");
        if (host == null || !LOCAL_HOST.matcher(host).matches()) return false;
        String peer = request.getRemoteAddr();
        if (peer == null || !peer.matches("[0-9a-fA-F:.]+")) return false;
        try {
            if (!InetAddress.getByName(peer).isLoopbackAddress()) return false;
        } catch (UnknownHostException e) {
            return false;
        }
        for (Enumeration<String> names = request.getHeaderNames(); names.hasMoreElements();) {
            String name = names.nextElement().toLowerCase(Locale.ROOT);
            if (name.equals("forwarded") || name.startsWith("x-forwarded-") || name.equals("x-real-ip")) return false;
        }
        return true;
    }
}
